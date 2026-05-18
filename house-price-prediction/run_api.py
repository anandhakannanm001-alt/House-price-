"""Start the FastAPI server and print the docs URL in the terminal."""

import uvicorn

HOST = "127.0.0.1"
PORT = 8000

if __name__ == "__main__":
    docs_url = f"http://{HOST}:{PORT}/docs"
    banner = f"\n{'=' * 50}\n  API docs: {docs_url}\n{'=' * 50}\n"
    print(banner, flush=True)
    uvicorn.run("api.main:app", host=HOST, port=PORT, reload=True)
