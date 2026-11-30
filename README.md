# Iris Pixel Art

- [notebook/](notebook/README.md) regroupe tous les notebooks de synchronisation Atlas, d’analyse, d’annotation LFM3, d’entraînement Iris‑3B, d’inférence et d’évaluation.
- [software/](software/README.md) propose un serveur MCP local qui génère des sprites avec Iris‑3B et peut appliquer un LoRA.
- [dataset-viewer/](dataset-viewer/README.md) contient la galerie et l’interface de consultation du dataset.
- [presentation/](presentation/README.md) contient la présentation Reveal.js modifiable du projet.
- [Architecture](ARCHITECTURE.md) relie Atlas, les annotations LFM3, l’entraînement LoRA, le serveur MCP et l’évaluation CLIP.

LFM3‑VL‑2B annote les images du dataset Atlas. Iris‑3B génère les images utilisées à l’inférence. Le notebook d’entraînement peut utiliser les légendes LFM3 pour préparer le LoRA qui sera chargé par le serveur MCP.
