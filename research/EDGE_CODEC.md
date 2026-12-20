# Coding the 20-bit state without the full graph

The [finite memory result](WIRING_THEOREM.md) generated the transition domains by exhaustive counting. The Python coder memoises all 2,939 intersections and 45,382 arcs. Here we test a lower-storage implementation of that same encoding. This is a derived algorithm for the **same** four-channel alphabet.

Let $U$ be the union graph of the permutations in one intersection, $k$ its number of matchings, and $e$ its number of edges. Flags $R,C$ indicate whether a row or column, respectively, has degree four. Exhaustive inspection of the existing graph suggests that the size of the subtree at a node depends on just these four small integers. Use the following **ordered** cases within each value of k.

| k | Conditions and subtree sizes |
|---|---|
| 1, 2, 3 | 1, 3, 13 respectively |
| 4 | If e = 8 return 17. If e = 9 return 69. If R and C return 62. Otherwise return 75. |
| 5 | 99 |
| 6 | If e = 10 return 655. Otherwise 951 with C, 627 without C. |
| 8 | 5,591 with R, 1,955 without R |
| 12 | 28,215 |
| 24 | 899,375 |

This table is an exact finite compilation if it agrees on **every** reachable node, and has no asserted extension to other sizes. Derive the one-frame event alphabet by choosing two distinct speech positions and nonempty sets of matching columns. These two column sets must be identical with at least two members, or disjoint. Conversely each such choice is realisable, with spare labels available for remaining columns. Generate child identifiers by sorted distinct intersections with the current node. Code 0 indicates immediate stopping. Increasing codes traverse the child subtrees in the Python order. Regenerate the ordered child list at each step. This trades working time for a smaller permanent data footprint.

## Deployment test

Independently of accuracy, test a distinct **AXW1** courier profile binding the same released INT8 sensor sections to four stations, two marked erasures, uniform treatment of co-best assignments and a ten-decimal tie convention. Use a new magic and explicit metadata. AXJ1 dispatch and saved results remain unchanged. No reinforcement signal enters this model.

Before interpreting the C implementation, compare all 2,939 subtree sizes, all 311 single-step events, and the complete 899,375-state decoding and encoding order to the independent certificate. Test both the eight-byte strengths and the three-byte code online. Include interrupted check/restart, invalid codes and malformed inputs. Evaluate seed 211 for every archived courier schedule and both alphabets on Windows x64 and ARM64. Count and publish any deviation from Python in perception, wiring sets, identifiers or selected route. Do not silently change either model to enforce parity. Report executable bytes, checkpoint, generated structures, and working state separately. Include the original numerical filter and mask comparisons regardless of performance. The three-byte identifier covers the persistent wiring only. It is neither a byte count for the full system nor a latency claim.
