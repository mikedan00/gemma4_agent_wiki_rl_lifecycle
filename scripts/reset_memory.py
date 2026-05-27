from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from src.config import AppConfig

cfg = AppConfig.from_env()
db = Path(cfg.memory_db_path)
if db.exists():
    db.unlink()
    print(f"deleted {db}")
else:
    print("memory db not found")
