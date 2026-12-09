// Meaning groups as collated readings, and a neutral word-level comparison with the main answer.
import type { RelationshipKind, Sample, Semantic } from "../api/types.ts";

export interface Group {
  letter: string;
  clusterIndex: number;
  size: number;
  members: Sample[];
  /** The main answer's meaning matches every member of this group. */
  fullyMatchesMain: boolean;
}

/** Groups in the algorithm's own order (cluster_index); size never decides the order. */
export function collate(semantic: Semantic, samples: readonly Sample[]): Group[] {
  const byId = new Map(samples.map((s) => [s.sample_answer_id, s]));
  const matching = new Set(semantic.primary_relationship.fully_matching_cluster_indices);
  return [...semantic.clusters]
    .sort((a, b) => a.cluster_index - b.cluster_index)
    .map((cluster, i) => ({
      letter: String.fromCharCode(65 + i),
      clusterIndex: cluster.cluster_index,
      size: cluster.size,
      members: cluster.sample_answer_ids
        .map((id) => byId.get(id))
        .filter((s): s is Sample => s !== undefined)
        .sort((a, b) => a.sample_index - b.sample_index),
      fullyMatchesMain: matching.has(cluster.cluster_index),
    }));
}

export const RELATIONSHIP_TEXT: Record<RelationshipKind, string> = {
  in_largest_cluster: "The main answer agrees with the largest group of samples.",
  in_smaller_cluster: "The main answer agrees with a smaller group of samples.",
  partial_equivalence_only: "The main answer agrees with some samples but with no whole group.",
  no_equivalent_sample: "The main answer agrees with none of the samples.",
};

export interface WordPiece {
  text: string;
  /** A word not found among the main answer's words (case and punctuation ignored). */
  differs: boolean;
  hasDigit: boolean;
}

function wordKey(word: string): string {
  return word.toLocaleLowerCase().replace(/[\p{P}\p{S}]/gu, "");
}

/** Lexical comparison only: it marks different words, never a judgement about them. */
export function wordDifferences(text: string, base: string): WordPiece[] {
  const baseWords = new Set(base.split(/\s+/u).map(wordKey).filter((w) => w !== ""));
  return text
    .split(/(\s+)/u)
    .filter((part) => part !== "")
    .map((part) => {
      const key = wordKey(part);
      return {
        text: part,
        differs: key !== "" && !/^\s+$/u.test(part) && !baseWords.has(key),
        hasDigit: /\p{Nd}/u.test(part),
      };
    });
}
