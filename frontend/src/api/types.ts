// Named aliases over the generated OpenAPI types. Nothing here is hand-copied from the backend.
import type { components } from "./schema.gen.ts";

type Schemas = components["schemas"];

export type About = Schemas["About"];
export type AboutState = Schemas["AboutState"];
export type AppResult = Schemas["AppResult"];
export type Answer = Schemas["Answer"];
export type Assessment = Schemas["Assessment"];
export type Cluster = Schemas["Cluster"];
export type EquivalenceEvidence = Schemas["EquivalenceEvidence"];
export type ErrorResponse = Schemas["ErrorResponse"];
export type Health = Schemas["Health"];
export type PrimaryRelationship = Schemas["PrimaryRelationship"];
export type Ready = Schemas["Ready"];
export type Risk = Schemas["Risk"];
export type Sample = Schemas["Sample"];
export type Semantic = Schemas["Semantic"];
export type Token = Schemas["Token"];
export type TokenAlternative = Schemas["TokenAlternative"];
export type AnalyzeRequest = Schemas["AnalyzeRequest"];
export type HistoryList = Schemas["HistoryList"];
export type HistorySummary = Schemas["HistorySummary"];
export type DeleteAll = Schemas["DeleteAll"];
export type ReadyComponents = Ready["components"];

export type RiskState = Schemas["State"]["risk_state"];
export type FailedStage = NonNullable<Assessment["failed_stage"]>;
export type RelationshipKind = PrimaryRelationship["primary_relationship"];

/** The only schema versions this frontend understands. Anything else fails visibly. */
export const ABOUT_SCHEMA_VERSION: About["schema_version"] = "secondlook.app_about.v1";
export const RESULT_SCHEMA_VERSION: AppResult["schema_version"] = "secondlook.app_result.v1";
export const HISTORY_SCHEMA_VERSION: HistoryList["schema_version"] = "secondlook.app_history.v1";
export const RISK_STATES: readonly RiskState[] = [
  "consistent",
  "uncertain",
  "high_risk",
  "not_assessed",
];
