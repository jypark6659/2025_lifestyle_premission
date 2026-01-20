import os
import sys
import logging
from typing import List, Dict, Optional
from dotenv import load_dotenv
from openai import OpenAI, APIError, APITimeoutError
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type
import colorama
from colorama import Fore, Style

# Load environment variables
load_dotenv()

# Initialize colorama
colorama.init()

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("chat_debug.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Constants
MAX_HISTORY_TURNS = 10  # Keep last 10 turns (20 messages)
DEFAULT_TIMEOUT = 30    # Seconds

class ConversationManager:
    """Manages chat history and context window."""
    def __init__(self):
        self.history: List[Dict[str, str]] = []
        self.system_prompt: Optional[Dict[str, str]] = None

    def set_system_prompt(self, content: str):
        self.system_prompt = {"role": "system", "content": content}

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self._trim_history()

    def _trim_history(self):
        """Keeps only the most recent MAX_HISTORY_TURNS * 2 messages."""
        if len(self.history) > MAX_HISTORY_TURNS * 2:
            self.history = self.history[-(MAX_HISTORY_TURNS * 2):]

    def get_messages(self) -> List[Dict[str, str]]:
        messages = []
        if self.system_prompt:
            messages.append(self.system_prompt)
        messages.extend(self.history)
        return messages

    def clear_history(self):
        self.history = []
        print(f"{Fore.YELLOW}System: Memory cleared.{Style.RESET_ALL}")

class ChatClient:
    """Wrapper for MiniMax API interactions with error handling."""
    def __init__(self):
        api_key = os.getenv("MINIMAX_API_KEY")
        base_url = os.getenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
        self.model = os.getenv("MINIMAX_MODEL", "MiniMax-M2.1-lightning")
        
        if not api_key:
            raise ValueError("MINIMAX_API_KEY not found in environment variables.")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"Initialized ChatClient with model: {self.model}")

    @retry(
        stop=stop_after_attempt(3), # Initial + 2 retries
        wait=wait_fixed(2),
        retry=retry_if_exception_type((APIError, APITimeoutError)),
        reraise=True
    )
    def generate_response(self, messages: List[Dict[str, str]]) -> str:
        try:
            start_time = sys.time() if hasattr(sys, 'time') else 0 # simple placeholder if needed, but we rely on simple logging
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                timeout=DEFAULT_TIMEOUT
            )
            
            # Usage tracking
            usage = response.usage
            if usage:
                logger.info(f"Usage - Prompt: {usage.prompt_tokens}, Completion: {usage.completion_tokens}, Total: {usage.total_tokens}")
            else:
                # Fallback estimation if usage not provided
                logger.info(f"Usage info not available. Response length: {len(response.choices[0].message.content)}")

            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error calling API: {e}")
            raise e

def main():
    print(f"{Fore.CYAN}=== MiniMax Chat CLI ==={Style.RESET_ALL}")
    print("Commands: 'exit' to quit, 'clear' to reset memory.")
    
    try:
        client = ChatClient()
        manager = ConversationManager()
        
        # Initial System Prompt
        default_prompt = "You are a helpful assistant. You must answer in Korean."
        sys_prompt = input(f"{Fore.GREEN}Enter System Prompt (default: {default_prompt}): {Style.RESET_ALL}").strip()
        if not sys_prompt:
            sys_prompt = default_prompt
        manager.set_system_prompt(sys_prompt)

        while True:
            try:
                user_input = input(f"\n{Fore.BLUE}User: {Style.RESET_ALL}").strip()
                
                if user_input.lower() == 'exit':
                    print("Goodbye!")
                    break
                
                if user_input.lower() == 'clear':
                    manager.clear_history()
                    continue

                if not user_input:
                    continue

                # Add User Message
                manager.add_message("user", user_input)

                # Generate Response
                print(f"{Fore.YELLOW}MiniMax is typing...{Style.RESET_ALL}")
                response_content = client.generate_response(manager.get_messages())
                
                # Display and Add Assistant Message
                print(f"{Fore.MAGENTA}MiniMax: {Style.RESET_ALL}{response_content}")
                manager.add_message("assistant", response_content)

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"\n{Fore.RED}An error occurred: {e}{Style.RESET_ALL}")

    except ValueError as ve:
        print(f"{Fore.RED}Configuration Error: {ve}{Style.RESET_ALL}")
        print(f"Please check your .env file.")
    except Exception as e:
        print(f"{Fore.RED}Fatal Error: {e}{Style.RESET_ALL}")

if __name__ == "__main__":
    main()
