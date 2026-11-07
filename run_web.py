"""Entry point to launch the Agentic FL Web Application Dashboard."""
import sys
from src.agentic_fl.web_app import start_server

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    start_server(port)

