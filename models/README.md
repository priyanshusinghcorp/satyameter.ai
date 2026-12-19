# TextCNN model files

The compatible TextCNN artifacts are included in this project bundle:

- `textcnn_nli.pt` — PyTorch checkpoint, model configuration, and encoding version.
- `textcnn_vocab.json` — token-to-ID vocabulary used by the checkpoint.
- `nli_comparison.json` — saved standalone MNLI benchmark snapshot for DeBERTa and TextCNN.

Keep `textcnn_nli.pt` and `textcnn_vocab.json` together. The runtime checks that their dimensions, token IDs, class order, and encoder version match before it enables either CNN-related mode. An incompatible checkpoint is rejected with a readable message; it is not silently substituted.

## How the models are used

- **Guarded RAG:** DeBERTa NLI only.
- **CNN Verification:** TextCNN NLI only, after claim-level evidence retrieval.
- **Guarded RAG + CNN:** DeBERTa and TextCNN probabilities are averaged. The starting weights are 50% / 50%; `ENSEMBLE_DEBERTA_WEIGHT` and `ENSEMBLE_TEXTCNN_WEIGHT` in `.env` can change them.
- **Unguarded baseline:** no verifier is run.

The benchmark JSON is a saved comparison on 3,000 general MNLI mismatched-validation examples. It is not a measurement of factual accuracy on the Satyameter corpus. The supplied snapshot reports a lower TextCNN score than DeBERTa, so the CNN and combined modes should remain experimental until they are tested on independently labelled project claims.

To retrain TextCNN, follow [`docs/TEXTCNN_SETUP.md`](../docs/TEXTCNN_SETUP.md). Retraining replaces the checkpoint and vocabulary, so keep a backup of the current pair first.
