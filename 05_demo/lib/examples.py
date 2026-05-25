"""Förinställda prompts för Action live-sidan.

Tre exempel som täcker alla tre verktygen, varvar svenska och engelska,
och visar CTO-relevanta scenarion.
"""

from dataclasses import dataclass


@dataclass
class Preset:
    label: str
    prompt: str
    expected_tool: str
    description: str


PRESETS: list[Preset] = [
    Preset(
        label="Mejla en kollega",
        prompt="Send email to anna@firma.se about the meeting being moved to 3pm",
        expected_tool="send_email",
        description="Klassisk strukturerare: fri text → strukturerat verktygsanrop.",
    ),
    Preset(
        label="Ring Claude",
        prompt="Ask Claude to explain the difference between symmetric and asymmetric cryptography",
        expected_tool="call_ai_api",
        description="Router-mönster: action väljer rätt leverantör (här: Anthropic).",
    ),
    Preset(
        label="Generera + skicka",
        prompt="Generate a Q3 board summary and email it to board@company.com",
        expected_tool="chain_ai_then_email",
        description="Kedjat verktyg: en aktion utlöser flera underliggande anrop.",
    ),
]
