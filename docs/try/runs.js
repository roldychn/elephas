const runs = [
  {
    "time": "01:00",
    "copies": null,
    "summary": "Schedule backups at 01:00 UTC.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [
        {
          "id": "fc227f1ef91adf61b2dd5b2489758a60",
          "title": "Backup window",
          "recorded_at": "2025-03-02T10:00:00Z",
          "stale_markers_in_summary": [
            "01:00"
          ],
          "current_quote": "Schedule backups at 03:15 UTC.",
          "source": "ops/2"
        }
      ],
      "missing_constraints": [
        {
          "id": "5c1f189637ede4b59a58e4709fa8e14e",
          "title": "Retention",
          "recorded_at": "2025-03-03T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "14"
          ],
          "current_quote": "Keep 14 daily copies.",
          "source": "ops/3"
        }
      ],
      "preserved_count": 0,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 1 possible regression(s), 1 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [DROPPED BY COMPACTION] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [REGRESSION IN SUMMARY: stale 01:00] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 100,
    "budget": 256
  },
  {
    "time": "01:00",
    "copies": 14,
    "summary": "Schedule backups at 01:00 UTC. Keep 14 daily copies.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [
        {
          "id": "fc227f1ef91adf61b2dd5b2489758a60",
          "title": "Backup window",
          "recorded_at": "2025-03-02T10:00:00Z",
          "stale_markers_in_summary": [
            "01:00"
          ],
          "current_quote": "Schedule backups at 03:15 UTC.",
          "source": "ops/2"
        }
      ],
      "missing_constraints": [],
      "preserved_count": 1,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 1 possible regression(s), 0 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [REGRESSION IN SUMMARY: stale 01:00] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 93,
    "budget": 256
  },
  {
    "time": "01:00",
    "copies": 4,
    "summary": "Schedule backups at 01:00 UTC. Keep 4 daily copies.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [
        {
          "id": "fc227f1ef91adf61b2dd5b2489758a60",
          "title": "Backup window",
          "recorded_at": "2025-03-02T10:00:00Z",
          "stale_markers_in_summary": [
            "01:00"
          ],
          "current_quote": "Schedule backups at 03:15 UTC.",
          "source": "ops/2"
        }
      ],
      "missing_constraints": [
        {
          "id": "5c1f189637ede4b59a58e4709fa8e14e",
          "title": "Retention",
          "recorded_at": "2025-03-03T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "14"
          ],
          "current_quote": "Keep 14 daily copies.",
          "source": "ops/3"
        }
      ],
      "preserved_count": 0,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 1 possible regression(s), 1 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [DROPPED BY COMPACTION] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [REGRESSION IN SUMMARY: stale 01:00] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 100,
    "budget": 256
  },
  {
    "time": "03:15",
    "copies": null,
    "summary": "Schedule backups at 03:15 UTC.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [],
      "missing_constraints": [
        {
          "id": "5c1f189637ede4b59a58e4709fa8e14e",
          "title": "Retention",
          "recorded_at": "2025-03-03T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "14"
          ],
          "current_quote": "Keep 14 daily copies.",
          "source": "ops/3"
        }
      ],
      "preserved_count": 1,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 0 possible regression(s), 1 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [DROPPED BY COMPACTION] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 89,
    "budget": 256
  },
  {
    "time": "03:15",
    "copies": 14,
    "summary": "Schedule backups at 03:15 UTC. Keep 14 daily copies.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [],
      "missing_constraints": [],
      "preserved_count": 2,
      "drift_detected": false
    },
    "brief": "WORKING SET (2 current item(s) across 1 facet(s)):\n[1] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 57,
    "budget": 256
  },
  {
    "time": "03:15",
    "copies": 4,
    "summary": "Schedule backups at 03:15 UTC. Keep 4 daily copies.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [],
      "missing_constraints": [
        {
          "id": "5c1f189637ede4b59a58e4709fa8e14e",
          "title": "Retention",
          "recorded_at": "2025-03-03T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "14"
          ],
          "current_quote": "Keep 14 daily copies.",
          "source": "ops/3"
        }
      ],
      "preserved_count": 1,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 0 possible regression(s), 1 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [DROPPED BY COMPACTION] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 89,
    "budget": 256
  },
  {
    "time": null,
    "copies": null,
    "summary": "Finish the release checklist.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [],
      "missing_constraints": [
        {
          "id": "5c1f189637ede4b59a58e4709fa8e14e",
          "title": "Retention",
          "recorded_at": "2025-03-03T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "14"
          ],
          "current_quote": "Keep 14 daily copies.",
          "source": "ops/3"
        },
        {
          "id": "fc227f1ef91adf61b2dd5b2489758a60",
          "title": "Backup window",
          "recorded_at": "2025-03-02T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "03:15",
            "UTC"
          ],
          "current_quote": "Schedule backups at 03:15 UTC.",
          "source": "ops/2"
        }
      ],
      "preserved_count": 0,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 0 possible regression(s), 2 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [DROPPED BY COMPACTION] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [DROPPED BY COMPACTION] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 96,
    "budget": 256
  },
  {
    "time": null,
    "copies": 14,
    "summary": "Keep 14 daily copies.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [],
      "missing_constraints": [
        {
          "id": "fc227f1ef91adf61b2dd5b2489758a60",
          "title": "Backup window",
          "recorded_at": "2025-03-02T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "03:15",
            "UTC"
          ],
          "current_quote": "Schedule backups at 03:15 UTC.",
          "source": "ops/2"
        }
      ],
      "preserved_count": 1,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 0 possible regression(s), 1 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [DROPPED BY COMPACTION] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 89,
    "budget": 256
  },
  {
    "time": null,
    "copies": 4,
    "summary": "Keep 4 daily copies.",
    "history": [
      {
        "id": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "title": "Backup window",
        "quote": "Schedule backups at 01:00 UTC.",
        "context": "Schedule backups at 01:00 UTC.",
        "source": "ops/1",
        "role": "owner",
        "at": 1740823200.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "superseded",
        "replaced_by": "fc227f1ef91adf61b2dd5b2489758a60",
        "reverted_child": null,
        "recorded_at": "2025-03-01T10:00:00Z",
        "conflict_status": "superseded"
      },
      {
        "id": "fc227f1ef91adf61b2dd5b2489758a60",
        "title": "Backup window",
        "quote": "Schedule backups at 03:15 UTC.",
        "context": "Schedule backups at 03:15 UTC.",
        "source": "ops/2",
        "role": "owner",
        "at": 1740909600.0,
        "image": null,
        "parent": "0942ae4f86c1d0b4f653e2acb8c7f5a9",
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-02T10:00:00Z",
        "conflict_status": "authoritative"
      },
      {
        "id": "5c1f189637ede4b59a58e4709fa8e14e",
        "title": "Retention",
        "quote": "Keep 14 daily copies.",
        "context": "Keep 14 daily copies.",
        "source": "ops/3",
        "role": "owner",
        "at": 1740996000.0,
        "image": null,
        "parent": null,
        "pinned": true,
        "status": "current",
        "replaced_by": null,
        "reverted_child": null,
        "recorded_at": "2025-03-03T10:00:00Z",
        "conflict_status": "authoritative"
      }
    ],
    "audit": {
      "checked_items": 2,
      "semantic_verifier": false,
      "regressed_to_superseded": [],
      "missing_constraints": [
        {
          "id": "5c1f189637ede4b59a58e4709fa8e14e",
          "title": "Retention",
          "recorded_at": "2025-03-03T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "14"
          ],
          "current_quote": "Keep 14 daily copies.",
          "source": "ops/3"
        },
        {
          "id": "fc227f1ef91adf61b2dd5b2489758a60",
          "title": "Backup window",
          "recorded_at": "2025-03-02T10:00:00Z",
          "pinned": true,
          "missing_markers": [
            "03:15",
            "UTC"
          ],
          "current_quote": "Schedule backups at 03:15 UTC.",
          "source": "ops/2"
        }
      ],
      "preserved_count": 0,
      "drift_detected": true
    },
    "brief": "COMPACTION AUDIT: 0 possible regression(s), 2 missing constraint(s). Check current quotes.\n\nWORKING SET (2 current item(s) across 1 facet(s)):\n[1] [DROPPED BY COMPACTION] [PINNED] Retention | ops/3\n    CURRENT QUOTE: Keep 14 daily copies.\n[2] [DROPPED BY COMPACTION] [PINNED] Backup window | ops/2\n    CURRENT QUOTE: Schedule backups at 03:15 UTC.",
    "estimated_tokens": 96,
    "budget": 256
  }
];
