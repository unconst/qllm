"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                     QUASAR - INFERENCE VERIFICATION SUBNET                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  COMMANDS                                                                    ║
║  ────────                                                                    ║
║  validate  - Run the validator loop (continuous)                             ║
║  mine      - Submit a Docker image to the chain (commit-reveal)              ║
║  list      - Show all miner submissions                                      ║
║                                                                              ║
║  MECHANISM                                                                   ║
║  ─────────                                                                   ║
║  Miners submit Docker images exposing an inference server. Validators run    ║
║  containers via Basilica, measuring generation throughput while verifying    ║
║  correctness by comparing logits at a random decode step.                    ║
║                                                                              ║
║  Container interface: inference(prompt, gen_len, logits_at_step)             ║
║    → Returns: {tokens, captured_logits, elapsed_sec}                         ║
║                                                                              ║
║  Verification: cosine similarity + max absolute diff on captured logits      ║
║  Scoring: throughput (tok/sec) if verified, infinity if failed               ║
║  Leader: epsilon-dominance, winner-take-all weights                          ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import asyncio
import random
import click
import numpy as np
import affinetes as af
import bittensor as bt
from typing import Dict, Any, List
from datetime import datetime


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              CONFIGURATION                                 ║
# ╚════════════════════════════════════════════════════════════════════════════╝

NETUID = int(os.environ.get("NETUID", 24))
EPSILON = 0.01
TEMPO = 360
CHUTES_API_KEY = os.environ.get("CHUTES_API_KEY")

# Inference configuration
PROMPT_LENGTH = 128
GENERATE_LENGTH = 512
LOGIT_CAPTURE_RANGE = (1, 50)
INFERENCE_TIMEOUT = 300

# Verification thresholds
COSINE_SIM_THRESHOLD = 0.99
MAX_ABS_DIFF_THRESHOLD = 0.1

# Defaults
DEFAULT_WALLET = os.environ.get("WALLET_NAME", "default")
DEFAULT_HOTKEY = os.environ.get("HOTKEY_NAME", "default")
DEFAULT_NETWORK = os.environ.get("NETWORK", "finney")
REFERENCE_MODEL = os.environ.get("REFERENCE_MODEL", "meta-llama/Llama-3.1-8B")

# Commit-reveal timing
BLOCKS_UNTIL_REVEAL = 100  # ~20 minutes
BLOCK_TIME = 12

# State
EVALUATED: Dict[str, Dict[str, Any]] = {}


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              LOGGING                                       ║
# ╚════════════════════════════════════════════════════════════════════════════╝

def log(msg: str, level: str = "info"):
    ts = datetime.now().strftime("%H:%M:%S")
    colors = {
        "info": "\033[36m▸\033[0m",
        "success": "\033[32m✓\033[0m",
        "error": "\033[31m✗\033[0m",
        "warn": "\033[33m⚠\033[0m",
        "start": "\033[33m→\033[0m",
    }
    click.echo(f"\033[90m{ts}\033[0m {colors.get(level, ' ')} {msg}")


def log_header(title: str):
    click.echo(f"\n\033[1m{'─' * 60}\033[0m")
    click.echo(f"\033[1m{title}\033[0m")
    click.echo(f"\033[1m{'─' * 60}\033[0m\n")


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              VERIFICATION                                  ║
# ╚════════════════════════════════════════════════════════════════════════════╝

def verify_logits(miner_logits: List[float], reference_logits: List[float]) -> Dict[str, Any]:
    """Compare miner's logits against reference within tolerance."""
    miner = np.array(miner_logits, dtype=np.float32)
    reference = np.array(reference_logits, dtype=np.float32)
    
    if miner.shape != reference.shape:
        return {"verified": False, "reason": "shape_mismatch"}
    
    norm_m, norm_r = np.linalg.norm(miner), np.linalg.norm(reference)
    if norm_m < 1e-9 or norm_r < 1e-9:
        return {"verified": False, "reason": "zero_norm"}
    
    cosine_sim = float(np.dot(miner, reference) / (norm_m * norm_r))
    max_abs_diff = float(np.max(np.abs(miner - reference)))
    verified = cosine_sim >= COSINE_SIM_THRESHOLD and max_abs_diff <= MAX_ABS_DIFF_THRESHOLD
    
    return {"verified": verified, "cosine_sim": cosine_sim, "max_abs_diff": max_abs_diff}


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              REFERENCE MODEL                               ║
# ╚════════════════════════════════════════════════════════════════════════════╝

class ReferenceModel:
    """Reference model for verification."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
    
    async def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        
        log(f"Loading reference model: {self.model_name}", "info")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.float16, device_map="auto"
        )
        self.model.eval()
        log("Reference model loaded", "success")
    
    async def inference(self, prompt: List[int], gen_len: int, logits_at_step: int) -> Dict[str, Any]:
        import torch
        import time
        
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([prompt], device=device)
        
        generated_tokens = []
        captured_logits = None
        past_key_values = None
        
        start_time = time.perf_counter()
        
        with torch.no_grad():
            outputs = self.model(input_ids, use_cache=True)
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            
            for step in range(gen_len):
                if step + 1 == logits_at_step:
                    captured_logits = next_token_logits[0].cpu().float().tolist()
                
                next_token = next_token_logits.argmax(dim=-1)
                generated_tokens.append(next_token.item())
                
                outputs = self.model(
                    next_token.unsqueeze(0), past_key_values=past_key_values, use_cache=True
                )
                past_key_values = outputs.past_key_values
                next_token_logits = outputs.logits[:, -1, :]
        
        return {
            "tokens": generated_tokens,
            "captured_logits": captured_logits,
            "elapsed_sec": time.perf_counter() - start_time
        }


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              CONTAINER EXECUTION                           ║
# ╚════════════════════════════════════════════════════════════════════════════╝

def generate_random_prompt(length: int) -> List[int]:
    return [random.randint(1, 32000) for _ in range(length)]


async def run_inference(
    hotkey: str, image: str, prompt: List[int], gen_len: int, logits_at_step: int
) -> Dict[str, Any]:
    """Run inference on miner's Docker container via Basilica."""
    env = None
    try:
        env = af.load_env( image=image )
        result = await env.inference(
            prompt=prompt, gen_len=gen_len, logits_at_step=logits_at_step,
            _timeout=INFERENCE_TIMEOUT
        )
        return {
            "tokens": result.get("tokens", []),
            "captured_logits": result.get("captured_logits"),
            "elapsed_sec": float(result.get("elapsed_sec", 0)),
            "success": True
        }
    except Exception as e:
        log(f"Container failed for {hotkey[:8]}...: {e}", "error")
        return {"error": str(e), "success": False}
    finally:
        if env:
            await env.cleanup()


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              SCORING & LEADER                              ║
# ╚════════════════════════════════════════════════════════════════════════════╝

async def evaluate_miner(hotkey: str, image: str, reference: ReferenceModel) -> Dict[str, Any]:
    """Evaluate: verify correctness + measure throughput in one call."""
    prompt = generate_random_prompt(PROMPT_LENGTH)
    gen_len = GENERATE_LENGTH
    logits_at_step = random.randint(*LOGIT_CAPTURE_RANGE)
    
    log(f"  prompt_len={len(prompt)}, gen_len={gen_len}, capture_step={logits_at_step}", "info")
    
    miner_result = await run_inference(hotkey, image, prompt, gen_len, logits_at_step)
    if not miner_result.get("success"):
        return {"score": float("inf"), "verified": False, "error": miner_result.get("error")}
    
    reference_result = await reference.inference(prompt, gen_len, logits_at_step)
    
    if miner_result.get("captured_logits") is None:
        log("  Miner did not return captured logits", "error")
        return {"score": float("inf"), "verified": False, "error": "no_logits"}
    
    verification = verify_logits(miner_result["captured_logits"], reference_result["captured_logits"])
    log(f"  cosine={verification.get('cosine_sim', 0):.4f}, max_diff={verification.get('max_abs_diff', 0):.4f}", "info")
    
    if not verification["verified"]:
        log("  FAILED verification", "error")
        return {"score": float("inf"), "verified": False, "verification": verification}
    
    elapsed = miner_result["elapsed_sec"]
    if elapsed <= 0:
        return {"score": float("inf"), "verified": True, "error": "invalid_elapsed"}
    
    throughput = gen_len / elapsed
    score = 1.0 / throughput if throughput > 0 else float("inf")
    
    log(f"  Throughput: {throughput:.1f} tok/sec", "success")
    return {"score": score, "verified": True, "throughput": throughput, "verification": verification}


def beats(i: str, j: str) -> bool:
    if i not in EVALUATED or j not in EVALUATED:
        return False
    return EVALUATED[i]["score"] < EVALUATED[j]["score"] - EPSILON


def select_leader() -> str | None:
    if not EVALUATED:
        return None
    verified = [hk for hk in EVALUATED if EVALUATED[hk].get("verified", False)]
    if not verified:
        return None
    candidates = [hk for hk in verified if not any(beats(o, hk) for o in verified if o != hk)]
    if not candidates:
        return None
    return min(candidates, key=lambda hk: EVALUATED[hk]["block"])


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              VALIDATOR LOOP                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝

async def poll_and_evaluate(subtensor: bt.AsyncSubtensor, block: int, reference: ReferenceModel):
    commits = await subtensor.get_all_revealed_commitments(NETUID, block=block)
    if not commits:
        return
    
    for hotkey, commit_data in commits.items():
        commit_block, docker_image = commit_data[-1]
        if hotkey in EVALUATED and EVALUATED[hotkey]["block"] == commit_block:
            continue
        
        log(f"New submission from {hotkey[:8]}... (block {commit_block})", "start")
        result = await evaluate_miner(hotkey, docker_image, reference)
        
        EVALUATED[hotkey] = {
            "block": commit_block,
            "image": docker_image,
            "score": result["score"],
            "verified": result.get("verified", False),
            "throughput": result.get("throughput", 0),
        }
        status = "success" if result.get("verified") else "error"
        log(f"Evaluated {hotkey[:8]}...: verified={result.get('verified')}, score={result['score']:.4f}", status)


async def set_weights(subtensor: bt.AsyncSubtensor, wallet: bt.Wallet):
    leader = select_leader()
    if not leader:
        log("No valid leader found", "warn")
        return
    
    throughput = EVALUATED[leader].get("throughput", 0)
    log(f"Leader: {leader[:8]}... ({throughput:.1f} tok/sec)", "success")
    
    metagraph = await subtensor.metagraph(NETUID)
    uids, weights = [], []
    
    for uid, hotkey in enumerate(metagraph.hotkeys):
        if hotkey in EVALUATED:
            uids.append(uid)
            weights.append(1.0 if hotkey == leader else 0.0)
    
    if uids:
        await subtensor.set_weights(
            wallet=wallet, netuid=NETUID, uids=uids, weights=weights, wait_for_inclusion=True
        )
        log(f"Set weights for {len(uids)} miners (leader gets 100%)", "success")


async def validator_loop(wallet_name: str, hotkey_name: str, network: str):
    subtensor = bt.AsyncSubtensor(network=network)
    wallet = bt.Wallet(name=wallet_name, hotkey=hotkey_name)
    
    log_header("QUASAR - Inference Verification Validator")
    log(f"Wallet: {wallet_name}/{hotkey_name}", "info")
    log(f"Network: {network}, NETUID: {NETUID}", "info")
    log(f"Reference model: {REFERENCE_MODEL}", "info")
    
    reference = ReferenceModel(REFERENCE_MODEL)
    await reference.load()
    
    last_weight_block = 0
    while True:
        current_block = await subtensor.get_current_block()
        await poll_and_evaluate(subtensor, current_block, reference)
        
        if current_block - last_weight_block >= TEMPO:
            log_header(f"Weight Update (block {current_block})")
            await set_weights(subtensor, wallet)
            last_weight_block = current_block
        
        await asyncio.sleep(12)


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                              CLI COMMANDS                                  ║
# ╚════════════════════════════════════════════════════════════════════════════╝

@click.group()
def cli():
    """Quasar - Inference Verification Subnet"""
    pass


@cli.command()
@click.option("--wallet", default=DEFAULT_WALLET, help="Wallet name")
@click.option("--hotkey", default=DEFAULT_HOTKEY, help="Hotkey name")
@click.option("--network", default=DEFAULT_NETWORK, help="Network (finney/test/local)")
def validate(wallet: str, hotkey: str, network: str):
    """Run the validator loop (continuous)."""
    asyncio.run(validator_loop(wallet, hotkey, network))


@cli.command()
@click.option("--wallet", default=DEFAULT_WALLET, help="Wallet name")
@click.option("--hotkey", default=DEFAULT_HOTKEY, help="Hotkey name")
@click.option("--network", default=DEFAULT_NETWORK, help="Network (finney/test/local)")
@click.option("--image", prompt="Docker Hub image", help="Docker image (e.g. user/repo:tag)")
def mine(wallet: str, hotkey: str, network: str, image: str):
    """Submit a Docker image to the chain (commit-reveal)."""
    
    async def submit():
        subtensor = bt.AsyncSubtensor(network=network)
        w = bt.Wallet(name=wallet, hotkey=hotkey)
        
        log_header("Submit Miner Docker Image")
        log(f"Wallet: {wallet}/{hotkey}", "info")
        log(f"Network: {network}, NETUID: {NETUID}", "info")
        log(f"Image: {image}", "info")
        
        # Check registration
        is_registered = await subtensor.is_hotkey_registered(NETUID, w.hotkey.ss58_address)
        if not is_registered:
            log(f"Hotkey {hotkey} not registered on subnet {NETUID}", "error")
            log("Register first: btcli subnet register --netuid {NETUID}", "info")
            return
        
        log("Submitting commit-reveal commitment...", "start")
        
        try:
            await subtensor.set_reveal_commitment(
                wallet=w,
                netuid=NETUID,
                data=image,
                blocks_until_reveal=BLOCKS_UNTIL_REVEAL,
                block_time=BLOCK_TIME
            )
            reveal_minutes = (BLOCKS_UNTIL_REVEAL * BLOCK_TIME) // 60
            log(f"Commitment submitted! Will reveal in ~{reveal_minutes} minutes", "success")
            log(f"Image: {image}", "info")
        except Exception as e:
            log(f"Failed to submit commitment: {e}", "error")
    
    asyncio.run(submit())


@cli.command("list")
@click.option("--network", default=DEFAULT_NETWORK, help="Network (finney/test/local)")
def list_miners(network: str):
    """Show all miner Docker submissions."""
    
    async def fetch_and_display():
        subtensor = bt.AsyncSubtensor(network=network)
        
        log_header(f"Miner Submissions - Subnet {NETUID}")
        log(f"Network: {network}", "info")
        
        current_block = await subtensor.get_current_block()
        commits = await subtensor.get_all_revealed_commitments(NETUID, block=current_block)
        
        if not commits:
            log("No revealed commitments found", "warn")
            return
        
        metagraph = await subtensor.metagraph(NETUID)
        hotkey_to_uid = {hk: uid for uid, hk in enumerate(metagraph.hotkeys)}
        
        # Table header
        click.echo()
        click.echo(f"{'UID':>5}  {'Hotkey':<12}  {'Block':>8}  {'Image':<50}")
        click.echo(f"{'─' * 5}  {'─' * 12}  {'─' * 8}  {'─' * 50}")
        
        # Sort by block (most recent first)
        sorted_commits = sorted(
            commits.items(),
            key=lambda x: x[1][-1][0] if x[1] else 0,
            reverse=True
        )
        
        for hotkey, commit_data in sorted_commits:
            if not commit_data:
                continue
            
            commit_block, docker_image = commit_data[-1]
            uid = hotkey_to_uid.get(hotkey, "?")
            short_hk = f"{hotkey[:8]}..."
            
            # Truncate long image names
            if len(docker_image) > 50:
                docker_image = docker_image[:47] + "..."
            
            click.echo(f"{uid:>5}  {short_hk:<12}  {commit_block:>8}  {docker_image:<50}")
        
        click.echo()
        log(f"Total: {len(commits)} miners with submissions", "info")
        log(f"Current block: {current_block}", "info")
    
    asyncio.run(fetch_and_display())


if __name__ == "__main__":
    cli()
