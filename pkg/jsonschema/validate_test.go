package jsonschema

import "testing"

func TestValidateObjectRequiredAndAdditional(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{"type": "string"},
			"age":  map[string]any{"type": "integer"},
		},
		"required":             []any{"name"},
		"additionalProperties": false,
	}

	if err := Validate(map[string]any{"name": "Ann", "age": float64(3)}, schema); err != nil {
		t.Fatal(err)
	}
	if err := Validate(map[string]any{"age": float64(3)}, schema); err == nil {
		t.Fatal("expected missing required")
	}
	if err := Validate(map[string]any{"name": "Ann", "extra": true}, schema); err == nil {
		t.Fatal("expected additionalProperties")
	}
}

func TestValidateArrayItemsEnum(t *testing.T) {
	schema := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "string",
			"enum": []any{"a", "b"},
		},
		"minItems": float64(1),
	}
	if err := Validate([]any{"a", "b"}, schema); err != nil {
		t.Fatal(err)
	}
	if err := Validate([]any{"c"}, schema); err == nil {
		t.Fatal("expected enum fail")
	}
	if err := Validate([]any{}, schema); err == nil {
		t.Fatal("expected minItems")
	}
}

func TestValidateAnyOfOneOf(t *testing.T) {
	schema := map[string]any{
		"anyOf": []any{
			map[string]any{"type": "string"},
			map[string]any{"type": "number"},
		},
	}
	if err := Validate("hi", schema); err != nil {
		t.Fatal(err)
	}
	if err := Validate(true, schema); err == nil {
		t.Fatal("expected anyOf fail")
	}

	one := map[string]any{
		"oneOf": []any{
			map[string]any{"type": "string"},
			map[string]any{"const": "x"},
		},
	}
	// "x" matches both string and const
	if err := Validate("x", one); err == nil {
		t.Fatal("expected oneOf dual match")
	}
	if err := Validate("y", one); err != nil {
		t.Fatal(err)
	}
}
