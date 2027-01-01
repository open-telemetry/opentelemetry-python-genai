def genai_referenced_attributes:
  . as $schema
  | ([
      semconv_spans({"v2": true})[],
      semconv_metrics({"v2": true})[],
      semconv_events({"v2": true})[]
    ]
    | map(.attributes // [])
    | add // []
    | map(select(.provenance.source?))) as $dependency_references
  | [
      $dependency_references[] as $reference
      | $schema.dependencies[$reference.provenance.source].registry.attributes[]
      | select(.key == $reference.key)
      | . + {root_namespace: (.key | split(".")[0])}
    ];

def genai_grouped_attributes:
  (semconv_attributes({"v2": true}) + genai_referenced_attributes)
  | unique_by(.key)
  | sort_by(.root_namespace, .key)
  | semconv_group_attributes_by_root_namespace;
