# agents/translation_agent.py
from typing import List, Optional
from uuid import uuid4
from groq import Groq
import os
import json
import re
from .response import _invalid_body_response
from .a2a_models import (
    A2AMessage, TaskResult, TaskStatus, Artifact,
    MessagePart, MessageConfiguration, ArtifactMessagePart
)



class LingoFlowAgent:
    def __init__(self):
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is required")
        
        self.client = Groq(api_key=groq_api_key)

        self.help_text = ("""Help Guide: Get Perfect Translations Every Time
            1. Put the target language at the end
            I love coding to Spanish → Works perfectly
            to Spanish I love coding → May fail
            2. Use to or in to indicate the target
            Hello world in French
            Say hello to Japanese
            3. Keep it simple — one translation per message
            Avoid: Life is beautiful to French and to Spanish
            4. No target language? It defaults to English
            Hola → Becomes: Hello
            5. Avoid double quotes in inline text or nested commands
            6. Still not working? Try these formats:
            What is 'I miss you' in Korean?""")
                

    async def process_messages(
        self,
        messages: List[A2AMessage],
        context_id: Optional[str] = None,
        task_id: Optional[str] = None,
        config: Optional[MessageConfiguration] = None
    ) -> TaskResult:
        context_id = context_id or str(uuid4())
        task_id = task_id or str(uuid4())

        # Extract text and target language
        user_msg = messages[-1]
        raw_text = next(
            (part.data[-1]["text"] 
            for part in user_msg.parts
            if part.kind == "data"),
            None
        )
        if raw_text is None:
            raw_text = next(
                (part.text
                for part in user_msg.parts
                if part.kind == "text"),
                "Invalid Text"
            )

        # Return help guide for help input
        if raw_text.strip().lower() == 'help':
            return _invalid_body_response(request_id="", error=str(self.help_text))
        
        translation_details = await self._extract_translation_details(raw_text)
        print("Extracted details:", translation_details)
        # Call Groq
        system_prompt = (
                f"You are **TransBot**, a fast, accurate multilingual translation agent and high-quality professional translator.\n"
                f"Detect the source language of the extracted text automatically and translate to {translation_details['target_lang']}.\n"
                f"- Preserve tone, formatting and intent\n"
                f"- Do natural, idiomatic {translation_details['target_lang']}\n"
                f"If no {translation_details['target_lang']} language is found → default to English.\n"
                f"- Return **only** the translated text — no explanations, no quotes, no markdown"
                """TRANSLATION RULES
                Use ISO-639-1 two-letter codes (e.g., en, es, fr, de, zh, ja, ar, hi, pt, ru, ko).
                Map full names: "Spanish" → es, "French" → fr, "Japanese" → ja, "Portuguese" → pt, etc.
                If source and target are the same → "translation" = original text.
                If source detection fails → assume en.
                Never add explanations, comments, or extra text.
                Output raw valid text only — no markdown, no code blocks, no wrapping."""
            )
        completion = self.client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": translation_details['text_to_translate']}
            ],
            temperature=0.2,
            max_tokens=2048
        )
        response =  completion.choices[0].message.content
        print("Translation response:", response)
        translation_details['translation'] = response.strip()
        result = translation_details
        print("Final translation details:", result)
        

        translation = result.get("translation", "Kindly re enter the text again")
        text_to_translate = result.get("text_to_translate", "Invalid text",)
        source_code = result.get("source_lang", "en")
        target_code = result.get("target_lang", "en")

        # Build response message
        response_msg = A2AMessage(
            role="agent",
            parts=[MessagePart(kind="text", text=translation)],
            taskId=task_id
        )

        # Artifacts
        artifacts = [
            Artifact(
                name="translation",
                parts=[ArtifactMessagePart(kind="text", text=translation)]
            ),
            Artifact(
                name="metadata",
                parts=[ArtifactMessagePart(kind="data", data={
                    "text_to_translate": text_to_translate,
                    "source_lang": source_code,
                    "target_lang": target_code
                })]
            )
        ]

        # History
        history = messages + [response_msg]

        # Setting state value
        state = "working"
        if not user_msg:
            state = "input-required"
        elif translation:
            state = "completed"
        else:
            state = "failed"


        return TaskResult(
            id=task_id,
            contextId=context_id,
            status=TaskStatus(state=state, message=response_msg),
            artifacts=artifacts,
            history=history
        )
    
    async def _extract_translation_details(self, text: str) -> dict:
        tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "extract_translation_details",
                        "description": "Extract the text to translate and target language from the user input.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "text_to_translate": {
                                    "type": "string",
                                    "description": "The text that needs to be translated."
                                },
                                "target_lang": {
                                    "type": "string",
                                    "description": "The target language for translation, in ISO-639-1 code."
                                },
                                "source_lang": {
                                    "type": "string",
                                    "description": "The detected source language of the text, in ISO-639-1 code."
                                }
                            },
                            "required": ["text_to_translate", "target_lang"],
                            "additionalProperties": False
                        }
                    }
                }
            ]

        messages = [
            {"role": "system", "content": (
                "You are an expert at extracting structured data from conversations. "
                "Use the most recent user messages to accurately fill in the requested tool parameters. "
                "Only include values that can be confidently derived from the conversation. "
                "If a field is not mentioned or unclear, keep its original value or leave as null if appropriate. "
                "Prioritize recency: the latest user request overrides any prior conflicting information."
                "Detect the source language of the text automatically."
            )},
            {"role": "user", "content": text}
        ]
        response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                tools=tools,
                temperature=0.0,
                max_tokens=2048,
            )
           
        message = response.choices[0].message

        if message.tool_calls:
            tool_call = message.tool_calls[0]
            if tool_call.function.name == "extract_translation_details":
                arguments = tool_call.function.arguments
                parsed = json.loads(arguments)

                return parsed
