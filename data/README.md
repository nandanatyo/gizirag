# Data (not included)

This folder is ignored by git except for this file. Expected layout:

```
data/dataset.json           question-answer pairs (fields: id, file, page_number,
                            chunk_index, context, question, answer)
data/corpus/*.chunks.json   one file per report: a list of
                            {pdf_name, page_number, chunk_index, text}
```

The research data consists of anonymized patient reports and is shared only with the
research team. Do not upload it to any public location.
