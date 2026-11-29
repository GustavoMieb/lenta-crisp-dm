# Datos

Esta carpeta está vacía en el repositorio. El notebook `02_comprension_datos.ipynb` descarga aquí el archivo
`lenta_dataset.csv.gz` (unos 145 MB) desde https://sklift.s3.eu-west-2.amazonaws.com/lenta_dataset.csv.gz y comprueba
que su MD5 sea `6ab28ff0989ed8b8647f530e2e86452f`, el mismo que valida `sklift.datasets.fetch_lenta`.

Los notebooks también guardan aquí archivos intermedios que se pueden regenerar:

- `lenta_float32.parquet`: el CSV convertido a Parquet en float32 (notebook 02),
- `hash_perfil.parquet`: huella de cada perfil para buscar perfiles repetidos (notebook 02),
- `particiones.csv`: qué registros son de desarrollo, cuáles de prueba y el fold de cada uno (notebook 03).
