from datasets import load_from_disk

#from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd

ds = load_from_disk("digikala_offline")

df = ds['train'].shuffle(seed=42).select(range(50000)).to_pandas()
df = df.reset_index(drop=True)

# table to text
def build_text(row):
    return f"""
        Product: {row['title_fa']} / {row['title_en']}
        category: {row['category_fa']}
        Brand: {row['brand_fa']}
        Description: {row['description_fa']}"""
        
df['text'] = (
    "Product: " + df['title_fa'] + " / " + df['title_en'] +
    "\ncategory: " + df['category_fa'] +
    "\nBrand: " + df['brand_fa'] +
    "\nDescription: " + df['description_fa']
)

#print(df.head(10))
#print(df["text"].isnull().sum())
#print(df["text"].sample(3).values)
#print(df["text"].iloc[0])


#creating embedding model 

embedding_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(embedding_name)
texts = df["text"].tolist()

'''
embeddings = model.encode(
    texts,
    batch_size=128,
    show_progress_bar= True,
    normalize_embeddings=True
)
'''
#run it for firt time then you can load using code blow
 
embeddings = np.load("embeddings.npy")
index = faiss.read_index("faiss.index")
df = pd.read_csv("data.csv")



#creating FAISS vector store
dim = embeddings.shape[1]

index = faiss.IndexFlatIP(dim)
index.add(np.array(embeddings).astype("float32"))


#search test
def search(query, k=5):
    q_vec = model.encode([query], normalize_embeddings=True, batch_size=1)
    
    D, I = index.search(np.array(q_vec).astype("float32"), k)
    
    for idx in I[0]:
       print(df.iloc[idx]["title_fa"])
       print(df.iloc[idx]["category_fa"])
       print("-"*50)
        


np.save("embeddings.npy", embeddings)

faiss.write_index(index, "faiss.index")
df.to_csv("data.csv", index=False)

search("کیبورد")