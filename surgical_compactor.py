import json
import logging
import threading
import urllib.request
from typing import List, Dict, Any
from agent.context_compressor import ContextCompressor, COMPRESSED_SUMMARY_METADATA_KEY
from hermes_cli.config import load_config

logger = logging.getLogger("agent")

class SurgicalCompactor(ContextCompressor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def name(self) -> str:
        return "surgical-compactor"

    def should_compress(self, current_tokens: int) -> bool:
        # Delegate to base class — uses self.threshold_tokens derived from
        # config context.compression.threshold × model context_length.
        # Anti-thrashing protection is also handled by the base class.
        return super().should_compress(current_tokens)

    def compress(self, messages: List[Dict[str, Any]], current_tokens: int = None, focus_topic: str = None, force: bool = False) -> List[Dict[str, Any]]:
        n_messages = len(messages)
        
        # Protect head (system prompt + first exchange)
        head_end = self._protect_head_size(messages)
        compress_start = self._align_boundary_forward(messages, head_end)
        
        # Use inherited token-budget tail protection — guarantees the most
        # recent user message AND the most recent assistant reply survive
        # compression. Falls back to a minimum message floor.
        compress_end = self._find_tail_cut_by_tokens(messages, head_end)
        
        # Sanity: if the tail budget covers everything, force a minimal cut
        if compress_end <= head_end:
            compress_end = head_end + 1
        
        # Protect the last 10 messages as a floor (LLMLingua needs room)
        tail_start = max(compress_end, compress_start + 1)
        
        # Compress everything between head and tail in one shot
        chunk_to_compress = messages[compress_start:tail_start]
        
        if not chunk_to_compress:
            return messages
        
        logger.info(f"SurgicalCompactor: Compressing {len(chunk_to_compress)} messages ({compress_start}:{tail_start}) via LLMLingua-2...")
        
        # Reference text for relevance scoring
        recent_active_message = str(messages[-1].get("content", "")) if len(messages) > 0 else ""
        reference_text = focus_topic if focus_topic else recent_active_message
        
        if not reference_text.strip():
            logger.warning("SurgicalCompactor: No reference text for scoring. Skipping.")
            return messages
        
        try:
            context_strings = [str(msg.get("content", "")) for msg in chunk_to_compress]
            
            payload = json.dumps({
                "context": context_strings,
                "question": reference_text[:4000],
                "rate": 0.65,
                "force_tokens": ["```", "```json", "```python", "{", "}"]
            }).encode()
            
            req = urllib.request.Request(
                "http://127.0.0.1:5000/compress",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            
            with urllib.request.urlopen(req, timeout=120) as resp:
                results = json.loads(resp.read().decode())
            
            # Check for server error
            if results.get("error"):
                logger.error(f"SurgicalCompactor: Server error: {results['error']}")
                return messages
            
            compressed_list = results.get("compressed_prompt_list", [])
            summary_text = "\n\n".join(compressed_list) if compressed_list else results.get("compressed_prompt", "")
            
            if not summary_text or len(summary_text.strip()) < 50:
                logger.warning(f"SurgicalCompactor: Compaction too short ({len(summary_text)} chars). Keeping original.")
                return messages
            
            summary_message = {
                "role": "assistant",
                "content": "[SYSTEM: High-signal context preserved by LLMLingua-2]\n" + summary_text,
                COMPRESSED_SUMMARY_METADATA_KEY: True,
            }
            
            # Replace middle section with single compressed message
            new_messages = messages[:compress_start] + [summary_message] + messages[tail_start:]
            logger.info(f"SurgicalCompactor: Compressed {len(chunk_to_compress)} messages -> 1 summary. Total: {n_messages} -> {len(new_messages)} messages.")
            return new_messages
            
        except Exception as e:
            logger.error(f"SurgicalCompactor failed: {e}")
            return messages

def register(ctx):
    engine = SurgicalCompactor(model="openai/qwen-architect")
    ctx.register_context_engine(engine)
