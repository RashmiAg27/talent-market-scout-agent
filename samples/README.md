# Sample runs

Generated from live Adzuna data. With keys in `.env`, from the project root:

```bash
python cli.py "Data Analyst" "Bangalore" --save samples/clear_data_analyst_bangalore
python cli.py "Engineer" "Texas" --save samples/ambiguous_engineer_texas
```

The second run pauses; answer the questions in the terminal. Each folder gets `brief.json`,
`brief.md`, `questions.json` (the questions asked and answers given) and `postings.csv`.
