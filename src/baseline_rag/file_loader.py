"""Multi-file loader for CSV, Excel, and JSON files."""

import pandas as pd
import json
from pathlib import Path
from typing import List, Dict, Any, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FileLoader:
    """A multi-file loader that can handle CSV, Excel, JSON, and JSONL files."""
    
    SUPPORTED_EXTENSIONS = {'.csv', '.xlsx', '.xls', '.json', '.jsonl'}
    
    def __init__(self):
        pass
    
    def load_file(self, file_path: Union[str, Path]) -> pd.DataFrame:
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}")
        
        logger.info(f"Loading file: {file_path}")
        
        if ext == '.csv':
            return self._load_csv(file_path)
        elif ext in {'.xlsx', '.xls'}:
            return self._load_excel(file_path)
        elif ext == '.json':
            return self._load_json(file_path)
        elif ext == '.jsonl':
            # Convert JSONL to DataFrame
            data = self._load_jsonl(file_path)
            return pd.DataFrame(data)
    
    def load_json(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Load JSON file and return as list of dictionaries."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return [data]
            else:
                raise ValueError("Unsupported JSON structure")
        except Exception as e:
            logger.error(f"Error loading JSON file {file_path}: {e}")
            raise
    
    def load_jsonl(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Load JSONL file and return as list of dictionaries."""
        try:
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
            logger.info(f"Loaded JSONL: {len(data)} records")
            return data
        except Exception as e:
            logger.error(f"Error loading JSONL file {file_path}: {e}")
            raise
    
    def load_excel(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Load Excel file and return as list of dictionaries."""
        df = self._load_excel(Path(file_path))
        return df.to_dict('records')
    
    def _load_csv(self, file_path: Path) -> pd.DataFrame:
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
            logger.info(f"Loaded CSV: {len(df)} rows, {len(df.columns)} columns")
            return df
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding='latin-1')
            logger.info(f"Loaded CSV with latin-1: {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    def _load_excel(self, file_path: Path) -> pd.DataFrame:
        try:
            df = pd.read_excel(file_path)
            logger.info(f"Loaded Excel: {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading Excel: {e}")
            raise

    def _load_json(self, file_path: Path) -> pd.DataFrame:
        """
        Load a JSON file into a DataFrame.
        Supports both list[dict] and dict structures.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                # Wrap dict into list if needed
                df = pd.DataFrame([data])
            else:
                raise ValueError("Unsupported JSON structure")
            logger.info(f"Loaded JSON: {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading JSON file {file_path}: {e}")
            raise
    
    def _load_jsonl(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load JSONL file and return as list of dictionaries."""
        try:
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
            logger.info(f"Loaded JSONL: {len(data)} records")
            return data
        except Exception as e:
            logger.error(f"Error loading JSONL file {file_path}: {e}")
            raise
    
    def load_multiple_files(self, file_paths: List[Union[str, Path]]) -> Dict[str, pd.DataFrame]:
        results = {}
        for file_path in file_paths:
            file_path = Path(file_path)
            try:
                df = self.load_file(file_path)
                results[file_path.stem] = df
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                continue
        return results
    
    def get_file_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        info = {
            'filename': file_path.name,
            'file_type': file_path.suffix.lower(),
            'file_size_mb': file_path.stat().st_size / (1024 * 1024),
            'supported': file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        }
        
        if info['supported']:
            try:
                ext = file_path.suffix.lower()
                if ext == '.csv':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        row_count = sum(1 for _ in f) - 1
                    df_sample = pd.read_csv(file_path, nrows=1)
                    info.update({
                        'estimated_rows': row_count,
                        'columns': len(df_sample.columns),
                        'column_names': list(df_sample.columns)
                    })
                elif ext in {'.xlsx', '.xls'}:
                    df_sample = pd.read_excel(file_path, nrows=5)
                    info.update({
                        'estimated_rows': 'unknown (Excel)',
                        'columns': len(df_sample.columns),
                        'column_names': list(df_sample.columns)
                    })
                elif ext == '.json':
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        info['estimated_rows'] = len(data)
                        if data and isinstance(data[0], dict):
                            info['columns'] = len(data[0])
                            info['column_names'] = list(data[0].keys())
                    else:
                        info['estimated_rows'] = 1
                        info['columns'] = len(data)
                        info['column_names'] = list(data.keys())
            except Exception as e:
                logger.warning(f"Could not get detailed info: {e}")
                info['error'] = str(e)
        return info


def load_menu_data(data_dir: Union[str, Path] = None) -> List[Dict[str, Any]]:
    """
    Convenience function to load menu data from the data directory.
    
    Args:
        data_dir: Path to data directory. If None, uses Config.DATA_DIR
        
    Returns:
        List of menu item dictionaries
    """
    if data_dir is None:
        from ..utils.config import Config
        data_dir = Config.DATA_DIR
    
    data_dir = Path(data_dir)
    loader = FileLoader()
    
    # Look for data files in order of preference
    preferred_files = [
        "TikkaJunction_Menu_All_Organized1-json.json",
        "TikkaJunction_Menu_All_Organized2-json.json", 
        "TikkaJunction_Menu_All-json1.json",
        "TikkaJunction_Menu_All-Organized-jsonl.jsonl",
        "TikkaJunction_Menu_All-jsonl.jsonl",
        "TikkaJunction_Menu_Format-Excel.xlsx"
    ]
    
    for filename in preferred_files:
        file_path = data_dir / filename
        if file_path.exists():
            try:
                logger.info(f"Loading menu data from: {filename}")
                
                if filename.endswith('.json'):
                    return loader.load_json(file_path)
                elif filename.endswith('.jsonl'):
                    return loader.load_jsonl(file_path)
                elif filename.endswith('.xlsx'):
                    return loader.load_excel(file_path)
                    
            except Exception as e:
                logger.warning(f"Failed to load {filename}: {e}")
                continue
    
    # If no preferred files found, try any supported file
    for file_path in data_dir.glob("*"):
        if file_path.suffix.lower() in {'.json', '.jsonl', '.xlsx'}:
            try:
                logger.info(f"Loading menu data from: {file_path.name}")
                
                if file_path.suffix.lower() == '.json':
                    return loader.load_json(file_path)
                elif file_path.suffix.lower() == '.jsonl':
                    return loader.load_jsonl(file_path)
                elif file_path.suffix.lower() == '.xlsx':
                    return loader.load_excel(file_path)
                    
            except Exception as e:
                logger.warning(f"Failed to load {file_path.name}: {e}")
                continue
    
    raise FileNotFoundError(f"No supported menu data files found in {data_dir}")
