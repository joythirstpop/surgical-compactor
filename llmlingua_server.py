from fastapi import FastAPI, Request
from pydantic import BaseModel
from llmlingua import PromptCompressor
import uvicorn
import logging
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llmlingua-server")

app = FastAPI()

# Global compressor — loaded once at startup
class Global:
    compressor = None

def parse_args():
    parser = argparse.ArgumentParser(description="LLMLingua-2 compression server")
    parser.add_argument("--device", default="cuda:0",
        help="Device to load model on (default: cuda:0). Use 'cpu' for CPU-only.")
    parser.add_argument("--port", type=int, default=5000,
        help="Port to listen on (default: 5000)")
    parser.add_argument("--model", default="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
        help="HuggingFace model name (default: microsoft/llmlingua-2-xlm-roberta-large-meetingbank)")
    return parser.parse_args()


def load_compressor(device="cuda:0", model_name=None):
    """Load the LLMLingua-2 compressor model."""
    model_name = model_name or "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
    logger.info(f"Loading {model_name} onto {device}...")
    compressor = PromptCompressor(
        model_name=model_name,
        use_llmlingua2=True,
        device_map=device,
    )
    logger.info("Model loaded successfully.")
    return compressor


class CompressRequest(BaseModel):
    context: list[str]
    question: str = ""
    rate: float = 0.33
    force_tokens: list[str] = ["```", "{", "}"]


@app.on_event("startup")
async def startup():
    args = parse_args()
    Global.compressor = load_compressor(device=args.device, model_name=args.model)


@app.post("/compress")
async def compress(req: CompressRequest):
    try:
        # Filter out empty strings that cause division-by-zero in LLMLingua
        filtered_context = [s for s in req.context if s.strip()]
        if not filtered_context:
            logger.warning("Empty context after filtering. Returning empty.")
            return {"compressed_prompt_list": []}

        result = Global.compressor.compress_prompt(
            context=filtered_context,
            question=req.question[:4000],
            rate=req.rate,
            force_tokens=req.force_tokens
        )
        compressed = result.get("compressed_prompt_list", [])
        logger.info(f"Compressed {len(filtered_context)} messages -> {len(compressed)} results, total chars: {sum(len(c) for c in compressed)}")
        return {"compressed_prompt_list": compressed}
    except Exception as e:
        logger.error(f"Compression failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"error": str(e), "compressed_prompt_list": []}


def main():
    args = parse_args()
    # Pre-load compressor so it's ready
    load_compressor(device=args.device, model_name=args.model)
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
