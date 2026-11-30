# Comparaison CLIP des modèles de pixel art

Ouvrir [clip_score.ipynb](clip_score.ipynb). Il compare des images déjà générées avec les mêmes prompts, les mêmes graines et des paramètres de génération documentés. Les 41 prompts couvrent personnages, créatures, objets, environnements, interfaces, effets et tuiles; un contre-prompt par exemple change un attribut à la fois.

Le calcul rapporte `100 × max(0, cosinus)` pour une lecture sur 100 et `2,5 × max(0, cosinus)`, la formule CLIPScore publiée. Ces échelles partagent le même cosinus et ne sont pas des notes de qualité absolue. Le rapport inclut la précision et la marge face au contre-prompt, ainsi qu’une différence appariée et son intervalle bootstrap à 95 %. Le rééchantillonnage respecte les familles de prompts, puis les prompts et les graines.

Les images transparentes sont compositées sur blanc avant le prétraitement standard de CLIP. Son redimensionnement peut lisser les pixels; la même chaîne s’applique à tous les modèles. CLIP a des limites pour les attributs fins, les négations et les nombres. Les contre-prompts mesurent donc la sensibilité de CLIP lui-même et ne remplacent pas une revue humaine aveugle ni des préférences collectées sur un échantillon représentatif.

Le modèle CLIP et le traitement d’images sont consignés avec leur empreinte, les versions logicielles, les graines, les prompts et le manifeste. Les données et résultats locaux sont écrits dans `work/`, ignoré par Git.

Références : [article CLIPScore](https://aclanthology.org/2021.emnlp-main.595/) et [évaluation des erreurs fines de CLIP](https://aclanthology.org/2024.findings-eacl.14/).
