import pandas as pd
from typing import List, Dict, Any
import re
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    source: str = ""
    def __len__(self): return len(self.content)
    def __str__(self): return f"Chunk {self.chunk_id}: {self.content[:100]}..."

class TextChunker:
    def __init__(self, chunk_size: int = 256, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[DocumentChunk]:
        if not text or not text.strip(): return []
        metadata = metadata or {}
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [DocumentChunk(text, metadata.copy(), "chunk_0", metadata.get('source', 'unknown'))]
        chunks, start, idx = [], 0, 0
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                last_part = text[max(start,end-100):end]
                sent_end = [m.end() for m in re.finditer(r'[.!?]\s+', last_part)]
                if sent_end: end = max(start,end-100)+sent_end[-1]
                else:
                    last_part = text[max(start,end-50):end]
                    word_bound = [m.start() for m in re.finditer(r'\s+', last_part)]
                    if word_bound: end = max(start,end-50)+word_bound[-1]
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_meta = metadata.copy()
                chunk_meta.update({'chunk_index': idx,'start_char':start,'end_char':end,'chunk_length':len(chunk_text)})
                chunks.append(DocumentChunk(chunk_text, chunk_meta, f"chunk_{idx}", metadata.get('source','unknown')))
                idx += 1
            start = max(start+1,end-self.chunk_overlap)
            if start >= len(text): break
        logger.info(f"Created {len(chunks)} chunks from text of length {len(text)}")
        return chunks

    def chunk_dataframe(self, df: pd.DataFrame, text_columns: List[str], metadata_columns: List[str] = None) -> List[DocumentChunk]:
        metadata_columns = metadata_columns or []
        all_chunks = []
        for idx,row in df.iterrows():
            text = " | ".join(str(row[col]) for col in text_columns if col in df.columns and pd.notna(row[col]))
            if not text: continue
            metadata = {'row_index': idx, 'source_columns': text_columns}
            for col in metadata_columns:
                if col in df.columns and pd.notna(row[col]): metadata[col]=row[col]
            for col in df.columns:
                if col not in text_columns+metadata_columns and pd.notna(row[col]): metadata[f"extra_{col}"]=row[col]
            row_chunks = self.chunk_text(text, metadata)
            for i,c in enumerate(row_chunks):
                c.chunk_id = f"row_{idx}_chunk_{i}"; c.source = f"dataframe_row_{idx}"
            all_chunks.extend(row_chunks)
        logger.info(f"Created {len(all_chunks)} chunks from {len(df)} rows")
        return all_chunks

class MenuChunker(TextChunker):
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50): super().__init__(chunk_size, chunk_overlap)
    def chunk_menu_data(self, df: pd.DataFrame) -> List[DocumentChunk]:
        mapping = self._identify_menu_columns(df)
        all_chunks = []
        for idx,row in df.iterrows():
            text = self._format_menu_item(row,mapping)
            if not text.strip(): continue
            metadata = {'row_index': idx,'item_type':'menu_item','source':'menu_data'}
            for col in df.columns:
                if pd.notna(row[col]): metadata[col.lower().replace(' ','_')]=row[col]
            chunks = self.chunk_text(text, metadata)
            for i,c in enumerate(chunks):
                c.chunk_id=f"menu_item_{idx}_chunk_{i}"; c.source=f"menu_item_{idx}"
            all_chunks.extend(chunks)
        return all_chunks

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[DocumentChunk]:
        return self.chunk_menu_data(pd.DataFrame(documents))

    def _identify_menu_columns(self, df: pd.DataFrame) -> Dict[str,str]:
        mapping = {}; cols_lower = [c.lower() for c in df.columns]
        name_p=['name','item','dish','product','title']; desc_p=['description','desc','details','info']
        price_p=['price','cost','amount','rate']; cat_p=['category','type','section','group']
        for col,c_lower in zip(df.columns,cols_lower):
            if any(p in c_lower for p in name_p): mapping['name']=col
            elif any(p in c_lower for p in desc_p): mapping['description']=col
            elif any(p in c_lower for p in price_p): mapping['price']=col
            elif any(p in c_lower for p in cat_p): mapping['category']=col
        return mapping

    def _format_menu_item(self,row,mapping):
        parts=[]
        if 'name' in mapping and pd.notna(row[mapping['name']]): parts.append(f"Item: {row[mapping['name']]}")
        if 'category' in mapping and pd.notna(row[mapping['category']]): parts.append(f"Category: {row[mapping['category']]}")
        if 'description' in mapping and pd.notna(row[mapping['description']]): parts.append(f"Description: {row[mapping['description']]}")
        if 'price' in mapping and pd.notna(row[mapping['price']]): parts.append(f"Price: {row[mapping['price']]}")
        for col in row.index:
            if col not in mapping.values() and pd.notna(row[col]) and str(row[col]).strip(): parts.append(f"{col}: {row[col]}")
        return " | ".join(parts)

def create_chunks_from_file(file_path: str, chunker_type: str = "menu"):
    from .file_loader import FileLoader
    from ..utils.config import Config
    df = FileLoader().load_file(file_path)
    if chunker_type=="menu": return MenuChunker(Config.CHUNK_SIZE,Config.CHUNK_OVERLAP).chunk_menu_data(df)
    return TextChunker(Config.CHUNK_SIZE,Config.CHUNK_OVERLAP).chunk_dataframe(df,list(df.columns))
