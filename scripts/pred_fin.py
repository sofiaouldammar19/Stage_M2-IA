from transformers import PreTrainedTokenizerFast

BASE = "/users/souldammar/stage_llm/stage_llm/models/camembertav2-base"

# Chargement DIRECT du backend, sans passer par tokenizer_config.json
t = PreTrainedTokenizerFast(tokenizer_file=f"{BASE}/tokenizer.json")
print("classe   :", type(t).__name__)
print("chambre  ->", t.tokenize("chambre"))
print("phrase   ->", t.tokenize("je voudrais une chambre pour quatre personnes"))

# Le backend déclare-t-il un pré-tokenizer ByteLevel ou WordPiece ?
print("pre_tok  :", t.backend_tokenizer.pre_tokenizer)
print("model    :", type(t.backend_tokenizer.model).__name__)