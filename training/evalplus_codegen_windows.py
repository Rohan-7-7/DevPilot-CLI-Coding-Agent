import sys

from evalplus.codegen import run_codegen
from evalplus.gen.util import openai_request
from fire import Fire


if __name__ == "__main__":
    if sys.platform == "win32":
        openai_request.make_auto_request = openai_request.make_request
    Fire(run_codegen)
