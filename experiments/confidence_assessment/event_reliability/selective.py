"""Exploratory V2. A post-fit reliability gate with independent within-block polarity checks."""
import numpy as np
from policy import assess,ramp
def decide(features):
    rows=[dict(r,**assess(r)) for r in features]
    for i,r in enumerate(rows):
        # Confidence uses independent *first-pass* references, excluding the evaluated event.
        pool=[t for j,t in enumerate(rows) if j!=i and not t['pass2'] and not t['edge'] and t['score']>=.70]
        same=[t for t in pool if t['sign']==r['sign']]
        opposite=len(pool)-len(same)
        conflict=opposite>=2 and opposite>=.8*len(pool)
        frac=r['z']/float(np.median([t['z'] for t in same])) if same else 0.
        route='keep'
        if conflict:route='polarity_conflict'
        elif r['pass2']:
            if len(same)<2:route='few_reliable_seeds'
            elif r['votes']<2 or r['loo']<.88:route='low_agreement'
            elif frac<.25 or r['score']<.65:route='weak_evidence'
        elif r['score']<.43:route='low_seed_score'
        # Leave strong pass-1 peaks untouched by this additional controller.
        g=.25+.75*ramp(r['score'],.43,.68)
        if r['pass2']:g=min(.85,g)
        r.update(trusted=len(pool),consistent=len(same),relative_height=frac,
                 status2=route,gain2=g if route=='keep' else 0.)
    return rows
