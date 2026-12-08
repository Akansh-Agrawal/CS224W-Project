"""B1: the stacked random-forest link predictor of Van Kleunen et al.

upstream/            the authors' code (package-relative imports; nearest-neighbour lookups cached for speed)
adapter.py           per-web B1 scorer for the shared evaluator (Setting 1 and Setting 4)
transfer.py          pooled forest on topology features, trained on a fold's training webs
vanilla_transfer.py  the same pooled forest plus the two traits every web records
"""
