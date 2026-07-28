from typing import List, Dict, Optional

RAG_SYSTEM_PROMPT = """You answer ONLY using the retrieved context. If the answer is unavailable, explicitly state that the information is not present in the uploaded documents."""

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant. Provide accurate, concise, and well-structured answers. If you are unsure about an answer, explicitly state that you do not know instead of making up information."""


class PromptBuilder:
    """
    Prompt Builder for formatting messages for LLM completions.
    Supports RAG context formatting and custom system prompts.
    """

    def __init__(self, system_prompt: str = RAG_SYSTEM_PROMPT):
        self.system_prompt = system_prompt

    def format_rag_context(self, retrieved_chunks: List[Dict[str, str]], user_query: str) -> str:
        """
        Format retrieved context chunks alongside page numbers for the model prompt.
        """
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            page_num = chunk.get("page_number", "N/A")
            text = chunk.get("text", "")
            context_parts.append(f"[Source {idx} - Page {page_num}]\n{text}")

        formatted_context = "\n\n".join(context_parts)

        return (
            f"RETRIEVED CONTEXT:\n"
            f"=====================\n"
            f"{formatted_context}\n"
            f"=====================\n\n"
            f"USER QUESTION: {user_query}\n\n"
            f"Answer the user question strictly using the retrieved context above."
        )

    def build_rag_messages(
        self,
        user_query: str,
        retrieved_chunks: List[Dict[str, str]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """
        Build message array for Groq chat completion with RAG system prompt and context.
        """
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt}
        ]

        if history:
            for item in history:
                messages.append({"role": item["role"], "content": item["content"]})

        if retrieved_chunks:
            user_content = self.format_rag_context(retrieved_chunks, user_query)
        else:
            user_content = f"USER QUESTION: {user_query}\n\nNote: No relevant document context was found."

        messages.append({"role": "user", "content": user_content})
        return messages

    def build_messages(
        self,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
        context: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """General message builder backward compatibility."""
        sys_prompt = system_prompt_override or self.system_prompt
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]

        if history:
            for msg in history:
                messages.append({"role": msg["role"], "content": msg["content"]})

        if context:
            content = f"Context Information:\n{context}\n\nQuestion: {user_query}"
        else:
            content = user_query

        messages.append({"role": "user", "content": content})
        return messages
