"""
Turn a fine-tuned Hugging Face model folder into a GGUF file plus an Ollama Modelfile.

  python scripts/export_ollama.py --model runs/qwen05-lora/model --out runs/qwen05-lora/ollama --quant q8_0

Needs a llama.cpp checkout (for convert_hf_to_gguf.py): --llama-cpp path, or it clones one.
Ollama itself does not train; it serves the trained model:

  ollama create shashankish -f runs/qwen05-lora/ollama/Modelfile
  ollama run shashankish "$(cat prompt.txt)"

The model is a plain text-completion model (no chat template): give it a creator's text,
one sentence per line, ending with a newline, and it writes the next sentence.
"""
import argparse
import os
import subprocess
import sys

MODELFILE = '''FROM ./model.gguf
TEMPLATE """{{{{ .Prompt }}}}"""
PARAMETER temperature 0
PARAMETER num_ctx 4096
PARAMETER num_predict 256
PARAMETER stop "[/EVT]"
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="q8_0", choices=["f16", "bf16", "q8_0"])
    ap.add_argument("--llama-cpp", default="llama.cpp")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(os.path.join(a.llama_cpp, "convert_hf_to_gguf.py")):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", a.llama_cpp], check=True)
    subprocess.run([sys.executable, os.path.join(a.llama_cpp, "convert_hf_to_gguf.py"), a.model,
                    "--outfile", os.path.join(a.out, "model.gguf"), "--outtype", a.quant], check=True)
    open(os.path.join(a.out, "Modelfile"), "w").write(MODELFILE)
    print("wrote", os.path.join(a.out, "model.gguf"), "and Modelfile")


if __name__ == "__main__":
    main()
