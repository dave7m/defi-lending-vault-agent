import "dotenv/config";

export const MORPHO_GRAPHQL_URL = "https://api.morpho.org/graphql";
export const MORPHO_CHAIN_ID = 8453;
export const MORPHO_DEFAULT_VAULT_ADDRESS =
  process.env[`VAULT_WHITELIST_${MORPHO_CHAIN_ID}`]?.split(",")[0]?.trim() ?? undefined;

export const MORPHO_MARKET_IDS = [
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
] as const;

export type MorphoMarketId = (typeof MORPHO_MARKET_IDS)[number];
