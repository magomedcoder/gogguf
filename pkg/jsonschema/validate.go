// Package jsonschema validates JSON values against a small Draft 2020-12 subset
// used by OpenAI response_format.json_schema (stdlib only; unknown keywords ignored).
package jsonschema

import (
	"fmt"
	"math"
	"strings"
)

// Validate checks that instance conforms to schema (map from JSON object).
// schema may be nil (always ok) or a non-object (error).
func Validate(instance any, schema any) error {
	if schema == nil {
		return nil
	}
	sch, ok := schema.(map[string]any)
	if !ok {
		return fmt.Errorf("jsonschema: schema must be an object")
	}
	return validate(instance, sch, "$")
}

func validate(instance any, schema map[string]any, path string) error {
	if err := checkType(instance, schema["type"], path); err != nil {
		return err
	}
	if err := checkConst(instance, schema, path); err != nil {
		return err
	}
	if err := checkEnum(instance, schema, path); err != nil {
		return err
	}

	switch v := instance.(type) {
	case map[string]any:
		if err := checkObject(v, schema, path); err != nil {
			return err
		}
	case []any:
		if err := checkArray(v, schema, path); err != nil {
			return err
		}
	case string:
		if err := checkString(v, schema, path); err != nil {
			return err
		}
	case float64:
		if err := checkNumber(v, schema, path); err != nil {
			return err
		}
	}

	if err := checkCombinators(instance, schema, path); err != nil {
		return err
	}
	return nil
}

func checkType(instance any, typ any, path string) error {
	if typ == nil {
		return nil
	}
	switch t := typ.(type) {
	case string:
		if !matchesType(instance, t) {
			return fmt.Errorf("%s: want type %q, got %s", path, t, typeName(instance))
		}
	case []any:
		for _, item := range t {
			s, ok := item.(string)
			if ok && matchesType(instance, s) {
				return nil
			}
		}
		return fmt.Errorf("%s: type does not match any of %v", path, t)
	}
	return nil
}

func matchesType(instance any, typ string) bool {
	switch typ {
	case "object":
		_, ok := instance.(map[string]any)
		return ok
	case "array":
		_, ok := instance.([]any)
		return ok
	case "string":
		_, ok := instance.(string)
		return ok
	case "number":
		_, ok := instance.(float64)
		return ok
	case "integer":
		f, ok := instance.(float64)
		return ok && f == math.Trunc(f) && !math.IsInf(f, 0) && !math.IsNaN(f)
	case "boolean":
		_, ok := instance.(bool)
		return ok
	case "null":
		return instance == nil
	default:
		return true // unknown type keyword: ignore
	}
}

func typeName(v any) string {
	if v == nil {
		return "null"
	}
	switch v.(type) {
	case map[string]any:
		return "object"
	case []any:
		return "array"
	case string:
		return "string"
	case float64:
		return "number"
	case bool:
		return "boolean"
	default:
		return fmt.Sprintf("%T", v)
	}
}

func checkConst(instance any, schema map[string]any, path string) error {
	c, ok := schema["const"]
	if !ok {
		return nil
	}
	if !deepEqualJSON(instance, c) {
		return fmt.Errorf("%s: const mismatch", path)
	}
	return nil
}

func checkEnum(instance any, schema map[string]any, path string) error {
	raw, ok := schema["enum"]
	if !ok {
		return nil
	}
	arr, ok := raw.([]any)
	if !ok {
		return nil
	}
	for _, item := range arr {
		if deepEqualJSON(instance, item) {
			return nil
		}
	}
	return fmt.Errorf("%s: value not in enum", path)
}

func checkObject(obj map[string]any, schema map[string]any, path string) error {
	if req, ok := schema["required"].([]any); ok {
		for _, r := range req {
			name, _ := r.(string)
			if name == "" {
				continue
			}
			if _, exists := obj[name]; !exists {
				return fmt.Errorf("%s: missing required property %q", path, name)
			}
		}
	}

	props, _ := schema["properties"].(map[string]any)
	for k, v := range obj {
		if props != nil {
			if sub, ok := props[k]; ok {
				subMap, ok := sub.(map[string]any)
				if !ok {
					continue
				}
				if err := validate(v, subMap, path+"."+k); err != nil {
					return err
				}
				continue
			}
		}
		if err := checkAdditionalProperty(k, v, schema, path); err != nil {
			return err
		}
	}
	return nil
}

func checkAdditionalProperty(key string, val any, schema map[string]any, path string) error {
	ap, ok := schema["additionalProperties"]
	if !ok {
		return nil
	}
	switch t := ap.(type) {
	case bool:
		if !t {
			return fmt.Errorf("%s: additional property %q not allowed", path, key)
		}
	case map[string]any:
		return validate(val, t, path+"."+key)
	}
	return nil
}

func checkArray(arr []any, schema map[string]any, path string) error {
	if n, ok := asFloat(schema["minItems"]); ok && float64(len(arr)) < n {
		return fmt.Errorf("%s: minItems %v, got %d", path, n, len(arr))
	}
	if n, ok := asFloat(schema["maxItems"]); ok && float64(len(arr)) > n {
		return fmt.Errorf("%s: maxItems %v, got %d", path, n, len(arr))
	}

	items, ok := schema["items"]
	if !ok {
		return nil
	}
	itemSchema, ok := items.(map[string]any)
	if !ok {
		return nil
	}
	for i, el := range arr {
		if err := validate(el, itemSchema, fmt.Sprintf("%s[%d]", path, i)); err != nil {
			return err
		}
	}
	return nil
}

func checkString(s string, schema map[string]any, path string) error {
	if n, ok := asFloat(schema["minLength"]); ok && float64(len([]rune(s))) < n {
		return fmt.Errorf("%s: minLength %v", path, n)
	}
	if n, ok := asFloat(schema["maxLength"]); ok && float64(len([]rune(s))) > n {
		return fmt.Errorf("%s: maxLength %v", path, n)
	}
	return nil
}

func checkNumber(n float64, schema map[string]any, path string) error {
	if m, ok := asFloat(schema["minimum"]); ok && n < m {
		return fmt.Errorf("%s: minimum %v, got %v", path, m, n)
	}
	if m, ok := asFloat(schema["maximum"]); ok && n > m {
		return fmt.Errorf("%s: maximum %v, got %v", path, m, n)
	}
	return nil
}

func checkCombinators(instance any, schema map[string]any, path string) error {
	if raw, ok := schema["allOf"].([]any); ok {
		for i, sub := range raw {
			m, ok := sub.(map[string]any)
			if !ok {
				continue
			}
			if err := validate(instance, m, fmt.Sprintf("%s/allOf/%d", path, i)); err != nil {
				return err
			}
		}
	}
	if raw, ok := schema["anyOf"].([]any); ok && len(raw) > 0 {
		okAny := false
		var errs []string
		for i, sub := range raw {
			m, ok := sub.(map[string]any)
			if !ok {
				continue
			}
			if err := validate(instance, m, fmt.Sprintf("%s/anyOf/%d", path, i)); err == nil {
				okAny = true
				break
			} else {
				errs = append(errs, err.Error())
			}
		}
		if !okAny {
			return fmt.Errorf("%s: anyOf failed: %s", path, strings.Join(errs, "; "))
		}
	}
	if raw, ok := schema["oneOf"].([]any); ok && len(raw) > 0 {
		matched := 0
		for i, sub := range raw {
			m, ok := sub.(map[string]any)
			if !ok {
				continue
			}
			if err := validate(instance, m, fmt.Sprintf("%s/oneOf/%d", path, i)); err == nil {
				matched++
			}
		}
		if matched != 1 {
			return fmt.Errorf("%s: oneOf matched %d schemas, want 1", path, matched)
		}
	}
	return nil
}

func asFloat(v any) (float64, bool) {
	f, ok := v.(float64)
	return f, ok
}

func deepEqualJSON(a, b any) bool {
	switch av := a.(type) {
	case nil:
		return b == nil
	case bool:
		bv, ok := b.(bool)
		return ok && av == bv
	case string:
		bv, ok := b.(string)
		return ok && av == bv
	case float64:
		bv, ok := b.(float64)
		return ok && av == bv
	case map[string]any:
		bv, ok := b.(map[string]any)
		if !ok || len(av) != len(bv) {
			return false
		}
		for k, v := range av {
			if !deepEqualJSON(v, bv[k]) {
				return false
			}
		}
		return true
	case []any:
		bv, ok := b.([]any)
		if !ok || len(av) != len(bv) {
			return false
		}
		for i := range av {
			if !deepEqualJSON(av[i], bv[i]) {
				return false
			}
		}
		return true
	default:
		return false
	}
}
