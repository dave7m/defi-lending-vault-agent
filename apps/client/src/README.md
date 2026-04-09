\# DeFi Lending Vault Agent  
<br/>This repository implements and evaluates multiple allocation strategies for a Morpho-based DeFi lending vault, including:  
<br/>\- Static allocation strategies  
\- Rule-based allocation strategies  
\- Reinforcement Learning (RL) policies  
\- A live TypeScript reallocation bot (on-chain execution)  
\- A Python offline training + backtesting pipeline  
<br/>\---  
<br/>\# 📦 Repository Overview  
<br/>\## TypeScript (Live Bot + Backtesting + RL)  
<br/>Located in:

apps/client/src

\### Key Files  
<br/>\- \`bot.ts\` - executes reallocations on-chain  
\- \`script.ts\` - entrypoint for live bot  
\- \`testStaticLive.ts\` - dry-run against real vault  
\- \`testStaticStrategy.ts\` - local mock test  
\- \`backtest/runBacktest.ts\` - historical simulator  
\- \`rl/\*\` - RL environment + training scripts  
<br/>\### Strategies

strategies/marketV1/

\- \`staticAllocation\`  
\- \`ruleBased\`  
\- \`pythonAgent\` (external policy service)  
<br/>\### Utilities  
<br/>\- \`utils/fetchers.ts\` - fetch Morpho data  
<br/>\---  
<br/>\## Config Package  
<br/>Located in:

apps/config

Handles:  
<br/>\- chain configuration  
\- strategy selection  
\- environment variables  
<br/>\---  
<br/>\## Python (Offline RL + Backtesting)  
<br/>Includes:  
<br/>\- backtesting engine  
\- dataset pipeline  
\- transition generation  
\- normalization  
\- BC / TD3-BC training  
<br/>\### Key Files

backtest.py  
baselines.py  
dataset.py  
features.py  
ml_dataset.py  
normalize.py  
reward.py  
split.py  
td3bc.py  
transitions.py  
train_bc.py  
train_td3bc.py

\---  
<br/>\# ⚙️ 1. Prerequisites  
<br/>\## Node / TypeScript  
<br/>\- Node.js  
\- pnpm  
<br/>\## Python  
<br/>\- Python 3.10+  
\- virtualenv recommended  
<br/>\---  
<br/>\# 📥 2. Installation  
<br/>From repo root:  
<br/>\`\`\`bash  
pnpm install

OR

npm install

**Build Config Package**

cd apps/config  
pnpm build

If you see:

Cannot find module '@vault-v2-reallocation-bot/config'

Fix:

- build apps/config
- ensure apps/config/dist exists
- open repo root in editor

**🔐 3. Environment Variables**

**Required (Base chain: 8453)**

You provided:

\$env:BASE_RPC_URL="<https://mainnet.base.org>"  
\$env:TEST_VAULT_ADDRESS="0xaaaC7eaa39A1Ca1520306d440A0494e9Ad24D3cC"  
\$env:EXECUTION_INTERVAL_8453="60"  
\$env:REALLOCATOR_PRIVATE_KEY_8453="f7d4d272e6b6f1826665ab024bd852bf4563685f6e907eadbb94b84606a32130"

**Expected .env format**

Create:

apps/config/.env

RPC_URL_8453=<https://mainnet.base.org>  
VAULT_WHITELIST_8453=0xaaaC7eaa39A1Ca1520306d440A0494e9Ad24D3cC  
REALLOCATOR_PRIVATE_KEY_8453=0xf7d4d272e6b6f1826665ab024bd852bf4563685f6e907eadbb94b84606a32130  
EXECUTION_INTERVAL_8453=60

**⚠️ Notes**

- Private key must be:
  - 64 hex chars
  - prefixed with 0x
- Wallet must:
  - be authorized reallocator
  - hold ETH on Base

**🤖 4. Live Bot Execution**

From:

cd apps/client

Run:

pnpm tsx src/script.ts

**Behavior**

Bot will:

- fetch vault data
- compute allocation
- estimate gas
- send transaction if needed

**📊 5. Strategies**

**Static Allocation**

**Description**

- 10% idle reserve
- 90% equally split

**Config**

strategy: "smokeTest"

**Rule-Based Allocation**

**Description**

- 10% idle
- score based on:
  - utilization
  - allocation inertia

**Config**

strategy: "ruleBased"

**Run**

pnpm tsx src/script.ts

**🧪 6. Testing / Dry Runs**

**Static (real vault, no tx)**

pnpm tsx src/testStaticLive.ts

**Static (mock)**

pnpm tsx src/testStaticStrategy.ts

**📈 7. Historical Backtesting (TypeScript)**

Entry:

src/backtest/runBacktest.ts

**Run Static**

pnpm --filter client exec tsx src/backtest/runBacktest.ts static-equal  
pnpm --filter client exec tsx src/backtest/runBacktest.ts static-tvl

**Run Rule-Based**

pnpm --filter client exec tsx src/backtest/runBacktest.ts rule-balanced  
pnpm --filter client exec tsx src/backtest/runBacktest.ts rule-apy  
pnpm --filter client exec tsx src/backtest/runBacktest.ts rule-apytvl

**Output**

Backtest summary  
{  
finalAssets,  
totalReturnPct,  
annualizedReturnPct,  
totalGasAssets,  
totalRebalances,  
maxDrawdownPct  
}

CSV saved

**🧠 8. RL Environment (TypeScript)**

**Test environment**

pnpm --filter client exec tsx src/rl/testEnv.ts

**Evaluate policies**

npx tsx src/rl/evaluatePolicies.ts

Includes:

- Static
- Rule-based
- Random

**Train simple policy**

npx tsx src/rl/trainSimplePpo.ts

Output:

src/rl/bestSimplePolicy.json

**Evaluate learned policy**

npx tsx src/rl/evaluateLearnedPolicy.ts

**Multi-seed training**

npx tsx src/rl/trainMultipleSeeds.ts

Output:

src/rl/seedRuns/

**🧪 9. Python Pipeline**

**Setup**

python -m venv .venv  
.venv\\Scripts\\Activate.ps1

**Install**

pip install -r requirements.txt

**Backtesting**

python test_backtest.py

**Dataset Checks**

python test_dataset.py  
python test_transitions.py  
python test_training.data.py

**Train BC**

python train_bc.py

Output:

../data/processed/bc_policy.pt

**Train TD3-BC**

python train_td3bc.py

Output:

../data/processed/td3bc_policy.pt

**Test TD3-BC**

python test_td3bc.py

**🔁 10. RL Dataset**

Transition format:

(state, action, reward, next_state, done)

**State includes**

- total assets
- gas price
- utilization
- weights
- supply / borrow
- APY

**Action**

- allocation weights

**Reward**

- yield
- gas cost penalty
- turnover penalty
- risk penalty

**📂 11. Dataset Files**

src/data/raw/morpho_market_dataset.json  
src/data/raw/morpho_market_history.json

Splits:

src/data/splits/

Schema:

data_schema.md

**🚀 12. Full Reproduction**

npx tsx src/index.ts  
npx tsx src/rl/evaluatePolicies.ts  
npx tsx src/rl/trainSimplePpo.ts  
npx tsx src/rl/evaluateLearnedPolicy.ts  
npx tsx src/rl/trainMultipleSeeds.ts

**📋 13. Common Commands**

**Build config**

cd apps/config  
pnpm build

**Run bot**

cd apps/client  
pnpm tsx src/script.ts

**Backtests**

pnpm --filter client exec tsx src/backtest/runBacktest.ts static-equal

**Python**

python train_td3bc.py

**❌ 14. Common Errors**

**Missing config module**

Cannot find module '@vault-v2-reallocation-bot/config'

Fix:

- build config
- ensure dist exists

**Missing private key**

No reallocator private key found for chainId 8453

**Invalid private key**

Must be:

0x + 64 hex chars

**Missing execution interval**

EXECUTION_INTERVAL_8453=60

**Empty vault list**

Bot prints \[\] \[\]

Fix:

VAULT_WHITELIST_8453=...

**Wrong strategy (pythonAgent error)**

pythonAgent.plan_error fetch failed

Fix:

strategy: "smokeTest" // or ruleBased

**🧭 15. Strategy Modes**

**Static**

- static-equal
- static-tvl

**Rule-Based**

- rule-balanced
- rule-apy
- rule-apytvl

**🧾 16. Notes**

- RL optimizes allocation weights, not interest rates
- Gas is approximated from Base RPC
- RL pipeline is partially experimental
- Python ↔ TS integration for live inference is not fully wired yet