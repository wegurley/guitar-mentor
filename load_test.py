#%%
import sys
print(sys.executable)
#%%
from langchain_community.document_loaders import DirectoryLoader, TextLoader
#%%
help(DirectoryLoader)
loader = DirectoryLoader("knowledge_base/theory", glob = "*.md", loader_cls = TextLoader)
# %%
docs = loader.load()

# %%
