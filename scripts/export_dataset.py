from dotenv import load_dotenv
load_dotenv()

from src.config import AppConfig
from src.dataset_exporter import export_training_dataset

cfg = AppConfig.from_env()
out = export_training_dataset(
    cfg.memory_db_path,
    cfg.export_dir,
    min_score=0.7,
    include_patterns=True,
    include_policy=True,
)
print(out)
