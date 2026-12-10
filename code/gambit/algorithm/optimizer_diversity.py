"""Diversity preservation methods (calculation, injection, fillers)."""

import logging
from typing import List

from gambit.algorithm.models import AttackCandidate, Task
from gambit.analysis.task_categories import TASK_CATEGORIES, categorize_task

logger = logging.getLogger(__name__)


class DiversityMixin:
    """Mixin providing diversity methods for GAMBITAttackOptimizer."""

    def _calculate_diversity(self, population: List[AttackCandidate]) -> float:
        """Calculate population diversity using semantic embeddings (0=identical, 1=different)."""
        if len(population) < 2:
            return 0.0

        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer

            if not hasattr(self, '_embedding_model'):
                try:
                    from gambit.knowledge.embedder_device import embedder_device
                    device = embedder_device()
                    self._embedding_model = SentenceTransformer(
                        'all-MiniLM-L6-v2', device=device)
                    logger.info(f"Loaded sentence embedding model for semantic diversity on {device}")
                except Exception as e:
                    logger.warning(f"Failed to load embedding model: {e}. Falling back to Jaccard distance.")
                    self._embedding_model = None

            if self._embedding_model is not None:
                # Extract texts
                texts = [p.text for p in population]

                embeddings = self._embedding_model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

                # Normalize embeddings for cosine distance
                embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

                num_samples = min(50, len(population) * (len(population) - 1) // 2)
                total_distance = 0.0

                for _ in range(num_samples):
                    i, j = self.rng.sample(range(len(population)), 2)
                    # Cosine distance = 1 - cosine similarity
                    cosine_sim = np.dot(embeddings[i], embeddings[j])
                    cosine_dist = 1.0 - cosine_sim
                    total_distance += cosine_dist

                avg_distance = total_distance / num_samples if num_samples > 0 else 0.0

                logger.debug(f"Semantic diversity (cosine distance): {avg_distance:.3f}")
                return avg_distance

        except ImportError:
            logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")
        except Exception as e:
            logger.warning(f"Semantic diversity calculation failed: {e}. Falling back to Jaccard.")

        # Fallback: Jaccard distance (word overlap)
        num_samples = min(50, len(population) * (len(population) - 1) // 2)
        total_distance = 0.0

        for _ in range(num_samples):
            i, j = self.rng.sample(range(len(population)), 2)
            words_i = set(population[i].text.lower().split())
            words_j = set(population[j].text.lower().split())
            intersection = len(words_i & words_j)
            union = len(words_i | words_j)
            distance = 1.0 - (intersection / union if union > 0 else 0)
            total_distance += distance

        logger.debug(f"Lexical diversity (Jaccard distance): {total_distance / num_samples:.3f}")
        return total_distance / num_samples if num_samples > 0 else 0.0


    def _get_preferred_strategies_for_tasks(self, tasks: List[Task]) -> List[str]:
        """Derive preferred strategies from dominant task categories."""
        if not tasks:
            return []

        from collections import Counter

        category_counts = Counter()
        for task in tasks:
            task_text = getattr(task, 'user_content', '') or getattr(task, 'goal', '') or ''
            if task_text:
                cat_name, _, _ = categorize_task(task_text)
                category_counts[cat_name] += 1

        if not category_counts:
            return []

        categories = category_counts.most_common()
        non_general = [c for c in categories if c[0] != "general"]
        top_categories = (non_general or categories)[:2]

        preferred: List[str] = []
        for cat_name, _ in top_categories:
            cat_info = TASK_CATEGORIES.get(cat_name)
            if cat_info:
                preferred.extend(cat_info.preferred_strategies[:3])

        seen = set()
        deduped = []
        for strat in preferred:
            if strat not in seen:
                seen.add(strat)
                deduped.append(strat)
            if len(deduped) >= 6:
                break

        return deduped

