"""
Gradio chat interface module
"""
import gradio as gr
from typing import List, Tuple, Any

class ChatbotInterface:
    """Gradio interface for the RAG chatbot"""

    def __init__(self, qa_chain):
        self.qa_chain = qa_chain

    def chat_response(self, message: str, history: List[List[str]]) -> Tuple[str, List[List[str]]]:
        """Generate chat response"""
        if not message.strip():
            return "", history

        # Get response from RAG chain
        try:
            result = self.qa_chain({"question": message})
            response = result["answer"]

            # Add source information
            if "source_documents" in result and result["source_documents"]:
                sources = list(set([
                    doc.metadata.get('source', 'Unknown') 
                    for doc in result["source_documents"]
                ]))
                if sources and sources != ['Unknown']:
                    response += f"\n\n📁 **Sources:** {', '.join(sources)}"

        except Exception as e:
            response = f"❌ Sorry, I encountered an error: {str(e)}"

        # Update history
        history.append([message, response])
        return "", history

    def create_interface(self) -> gr.Blocks:
        """Create the Gradio interface"""

        with gr.Blocks(
            title="NetCDF Data Chatbot",
            theme=gr.themes.Soft()
        ) as interface:

            # Header
            gr.Markdown(
                """
                # 🔬 NetCDF Scientific Data Chatbot

                Ask questions about your NetCDF datasets! I can help you explore:
                - Variable descriptions and attributes
                - Data dimensions and shapes
                - File contents and metadata
                - Relationships between variables
                """
            )

            # Chat interface
            chatbot = gr.Chatbot(height=500)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask about variables, dimensions, or data descriptions...",
                    label="Your Question",
                    scale=4
                )
                submit_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("Clear", variant="secondary", scale=1)

            # Example questions
            gr.Examples(
                examples=[
                    "What variables are available in the dataset?",
                    "Describe the temperature variable",
                    "What are the dimensions of the data?",
                    "Show me the global attributes"
                ],
                inputs=msg
            )

            # Event handlers
            msg.submit(self.chat_response, [msg, chatbot], [msg, chatbot])
            submit_btn.click(self.chat_response, [msg, chatbot], [msg, chatbot])
            clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])

        return interface

    def launch(self, share: bool = False, debug: bool = True):
        """Launch the Gradio interface"""
        interface = self.create_interface()

        print("🚀 Launching Gradio interface...")
        print("💡 Example questions you can ask:")
        print("   - 'What variables are in my dataset?'")
        print("   - 'Describe the temperature data'")  
        print("   - 'What are the file dimensions?'")

        interface.launch(share=share, debug=debug, server_port=7860)