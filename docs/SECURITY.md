# Credentials and publication

This release was assembled from an explicit source-file allowlist. Private `.env` files, encrypted secrets, credentials, personal account suffixes, binding hashes, broker databases, ledgers, holdings, raw logs, local absolute paths and downloaded vendor bars were excluded. The example key is blank. The public dashboard contains only selected status fields and historical research metrics.

Do not commit an actual `.env`, `.env.txt`, `.secrets`, runtime state, log output or private key. `.gitignore` is preventive; it does not remove files already tracked or erase prior commits. Review `git diff --cached` and run a credential scanner before any future upload. Restrict exported dashboard data to the existing allowlist. GitHub Pages is public when enabled on this public repository.

The publication's scan covers the new release contents. It does not establish that every previous Git commit is credential-free. If a key has ever been shared or committed, revoke/rotate it at its provider; removal from the latest checkout is insufficient. No credential rotation was performed by this release.

Every shipped order call explicitly selects `TrdEnv.SIMULATE`. Neither the dashboard nor history downloader places orders. The paper flag is opt-in; live mode is unsupported. Paper tests can still create simulated orders when explicitly armed. Keep account bindings and order state private, and verify account and ledger ownership before running.
