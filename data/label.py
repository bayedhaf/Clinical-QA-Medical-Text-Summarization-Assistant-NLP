import pandas as pd
d = pd.read_csv('results/error_analysis_sample.csv', encoding='utf-8-sig')
d['label'] = (
  ["wrong fact","wrong fact","wrong fact","copy","wrong fact","wrong fact","wrong fact","wrong fact",
   "wrong fact","missing info","missing info","faithful","faithful","faithful","wrong fact"] +
  ["off-topic","wrong fact","missing info","missing info","off-topic","wrong fact","off-topic","off-topic",
   "off-topic","wrong fact","wrong fact","off-topic","wrong fact","off-topic","wrong fact"])
d.to_csv('results/error_analysis_labeled.csv', index=False, encoding='utf-8-sig')
print(d.groupby(['task','label']).size())