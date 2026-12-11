Attention and Transformers in PyTorch: Lab Notes

A hands-on walkthrough of attention, from a dictionary-lookup toy example up to PyTorch's built-in Transformer encoder.

Requirements
Python 3.8+
PyTorch
matplotlib (for plotting embeddings)
torchtext (optional; must match your PyTorch version, e.g. torch 2.3 ↔ torchtext 0.18)
bash
pip install torch matplotlib
Contents
1. Attention as a dictionary lookup

Translate French to English word by word using one-hot vectors:

K: stacked one-hot vectors for the input (French) words
V: one-hot vectors for the translations, in the same row order as K
q @ K.T @ V: selects the translation of the query word q
python
print(translate("le chat est sous la table"))  # the cat is under the table
2. Tokenizing and building a vocabulary
tokenizer splits text into tokens
vocab maps each token to an integer index, with <unk> (index 0) for unknown words
text_pipeline converts a sentence into a list of indices
3. Self-attention head with embeddings

Head(n_embd, vocab_size): embedding → positional encoding → keys / queries / values → softmax attention weights → output w @ v

4. Positional encoding

PositionalEncoding adds a fixed sin/cos vector to each embedding based on token position, so the model can tell word order apart. The implementation produces 3 columns, so n_embd must be 3.

5. Transformer encoder (exercise)
python
encoder_layer = nn.TransformerEncoderLayer(d_model=240, nhead=12)
transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=12)
x = torch.rand((20, 1, 240))          # (seq_len, batch, embed_dim)
print(transformer_encoder(x).shape)   # torch.Size([20, 1, 240])
Common errors
Error	Cause	Fix
KeyError: 'le'	Word missing from one_hot_in	Add it to the dictionary and rebuild K, V
NameError: name '...' is not defined	An earlier cell wasn't run	Run cells top to bottom (Run → Run All Cells)
unexpected keyword argument 'specials'	Old torchtext	Upgrade torchtext, or drop specials
SyntaxError on ``` or output text	Pasted chat formatting or example output into a cell	Paste only the Python code
UserWarning: enable_nested_tensor	Harmless warning	Pass enable_nested_tensor=False
Rules to remember
embed_dim must be divisible by num_heads
Default tensor layout is (seq_len, batch, embed_dim); with batch_first=True it is (batch, seq_len, embed_dim)
Run notebook cells in order; later cells depend on names defined earlier
#### I wontRemove Mother Fiuckers
