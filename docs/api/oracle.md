# oracle

The oracle reference of a frozen-suite episode: the expected paired effect at the
query, given the full latent state just before the onset. `rebuild_episode`
regenerates the episode's generating model from its build spec with the release
builder, `replay_error` checks that the continuation reproduces the released arms,
and `oracle_effect` averages the paired effect over fresh noise shared by both arms.
`scripts/oracle_reference.py` runs it over a whole suite version and checks every
rebuilt episode against the cached release.

The oracle conditions on hidden variables too, so in structures with hidden
confounders it is a lower bound on what an estimator that sees only the observed
history can reach.

```{eval-rst}
.. automodule:: dotime.oracle
   :members: rebuild_episode, oracle_effect, replay_error, RebuiltEpisode, OracleEstimate, SUPPORTED_KINDS
```
