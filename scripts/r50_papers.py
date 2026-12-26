from pathlib import Path
from pypdf import PdfReader
import logging
logging.disable(logging.WARNING)
for p in sorted((Path.home()/'Desktop'/'DoomFly论文').glob('*.pdf')):
    k='cn' if 'translated' in p.name else p.name[:2]
    doc=PdfReader(p)
    text='\f'.join(page.extract_text() for page in doc.pages)
    Path('runs/r50',k+'.txt').write_text(text,encoding='utf8')
    print(k,len(doc.pages),len(text),flush=True)
