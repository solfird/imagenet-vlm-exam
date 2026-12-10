"""vLLM reasoning-parser plugin: Gemma 4's parser with thinking forced on.

Why (2026-12-10): offline, vLLM builds the structured-output reasoner without the request's chat_template_kwargs
(the OpenAI server passes them as reasoning_parser_kwargs; LLM.chat does not). Gemma 4's parser then assumes thinking
is off, so the name lock applies from the first token and the model cannot open its thought channel: on the design set
all 500 outputs were bare names of 5 tokens, no <|channel> marker. This class sets enable_thinking=True for the parser
only; the chat template still gets it from chat_template_kwargs as before.
Used with LLM(reasoning_parser="gemma4_thinking", reasoning_parser_plugin=<this file>).
"""

from vllm.reasoning import ReasoningParserManager

_Base = ReasoningParserManager.get_reasoning_parser("gemma4")


@ReasoningParserManager.register_module("gemma4_thinking")
class Gemma4Thinking(_Base):  # type: ignore[misc, valid-type]
    def __init__(self, tokenizer, *args, **kwargs) -> None:
        kw = dict(kwargs.get("chat_template_kwargs") or {})
        kw["enable_thinking"] = True
        kwargs["chat_template_kwargs"] = kw
        super().__init__(tokenizer, *args, **kwargs)
