import { defineConfig } from "drizzle-kit";

// Only require DATABASE_URL if we're actually using the database
// For development with in-memory storage, this is optional
const databaseUrl = process.env.DATABASE_URL || "postgresql://dummy:dummy@localhost:5432/dummy";

export default defineConfig({
  out: "./migrations",
  schema: "./shared/schema.ts",
  dialect: "postgresql",
  dbCredentials: {
    url: databaseUrl,
  },
});
