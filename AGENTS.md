Input data: https://docs.google.com/spreadsheets/d/1Nz7i3LeAZYyawB6NZht25-aBVLOVj4dh/edit?gid=382095769#gid=382095769

This data records the results of the following experiment.  In response to queries, 3 tools return answers.  ARAGORN_ARA, ARAX_ARA, and BTE_ARA.  Each of these sets of answers is then ranked by two tools ARAGORN_RANKER and ARAX_RANKER.  

We are trying to determine

1. Is there an appreciable difference between the two rankers
2. Is one better than the other. Some answers are marked "TopAnswer" and others are marked "NeverShow", indicating answers that we would like to rank high or low.

We are going to build analysis scripts that answer these questions.  The scripts will all be in python. I should be able to run them easily rather than just seeing your results.  They should generate simple tabular outputs as well as plots.  Use uv to manage libraries such as matplotlib. DO NOT INSTALL ANYTHING INTO THE SYSTEM REPOS.

For question 1, I want to see correlation betwen the two rankers globally, per question, and per ARA.
For question 2, I want to calculate measures of sensitivity and specificity such as hits@k. hits@k is sometimes described as is there a hit in the first k, but I prefer the version of "how many hits are in the top k".
