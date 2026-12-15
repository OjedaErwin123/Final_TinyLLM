#pragma once

// Lector mínimo de JSON para los tests (reference.json de export.py). Acepta el JSON estándar:
// objetos, arreglos, números, strings (con escapes; \u solo del plano básico), true, false y
// null. Lanza std::runtime_error con la posición si el texto no es JSON válido.

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tinyllm::testing {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type() const { return type_; }
  double number() const { return expect(Type::Number), number_; }
  bool boolean() const { return expect(Type::Bool), boolean_; }
  const std::string& str() const { return expect(Type::String), str_; }
  std::size_t size() const {
    return type_ == Type::Array ? array_.size() : (expect(Type::Object), object_.size());
  }
  const Json& operator[](std::size_t i) const {
    expect(Type::Array);
    if (i >= array_.size()) throw std::out_of_range("índice de arreglo JSON fuera de rango");
    return array_[i];
  }
  const Json& operator[](const std::string& key) const {
    expect(Type::Object);
    for (const auto& [k, v] : object_) {
      if (k == key) return v;
    }
    throw std::out_of_range("falta la clave JSON \"" + key + "\"");
  }
  template <typename T>
  std::vector<T> numbers() const {  // un arreglo de números como vector<T>
    expect(Type::Array);
    std::vector<T> out;
    out.reserve(array_.size());
    for (const Json& v : array_) out.push_back(static_cast<T>(v.number()));
    return out;
  }

  static Json parse(std::string_view text) {
    Parser p{text, 0};
    Json v = p.value();
    p.skipSpace();
    if (p.i != text.size()) p.fail("texto sobrante después del valor");
    return v;
  }
  static Json load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("no se pudo abrir " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return parse(ss.str());
  }

 private:
  void expect(Type t) const {
    if (type_ != t) throw std::runtime_error("tipo de valor JSON inesperado");
  }

  struct Parser {
    std::string_view s;
    std::size_t i;

    [[noreturn]] void fail(const std::string& why) const {
      throw std::runtime_error("JSON inválido en la posición " + std::to_string(i) + ": " + why);
    }
    void skipSpace() {
      while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    char peek() {
      skipSpace();
      if (i >= s.size()) fail("fin inesperado");
      return s[i];
    }
    void literal(std::string_view word) {
      if (s.substr(i, word.size()) != word) fail("se esperaba " + std::string(word));
      i += word.size();
    }
    Json value() {
      Json v;
      const char c = peek();
      if (c == '{') {
        v.type_ = Type::Object;
        ++i;
        if (peek() == '}') return ++i, v;
        while (true) {
          if (peek() != '"') fail("se esperaba una clave");
          std::string key = string();
          if (peek() != ':') fail("se esperaba ':'");
          ++i;
          v.object_.emplace_back(std::move(key), value());
          const char sep = peek();
          ++i;
          if (sep == '}') return v;
          if (sep != ',') fail("se esperaba ',' o '}'");
        }
      }
      if (c == '[') {
        v.type_ = Type::Array;
        ++i;
        if (peek() == ']') return ++i, v;
        while (true) {
          v.array_.push_back(value());
          const char sep = peek();
          ++i;
          if (sep == ']') return v;
          if (sep != ',') fail("se esperaba ',' o ']'");
        }
      }
      if (c == '"') {
        v.type_ = Type::String;
        v.str_ = string();
        return v;
      }
      if (c == 't' || c == 'f') {
        v.type_ = Type::Bool;
        v.boolean_ = c == 't';
        literal(c == 't' ? "true" : "false");
        return v;
      }
      if (c == 'n') {
        literal("null");
        return v;
      }
      v.type_ = Type::Number;
      const std::size_t start = i;
      while (i < s.size() && std::string_view("+-0123456789.eE").find(s[i]) != std::string::npos) {
        ++i;
      }
      const std::string token(s.substr(start, i - start));
      char* end = nullptr;
      v.number_ = std::strtod(token.c_str(), &end);
      if (token.empty() || end != token.c_str() + token.size()) fail("número inválido");
      return v;
    }
    std::string string() {
      ++i;  // comilla inicial
      std::string out;
      while (true) {
        if (i >= s.size()) fail("string sin cerrar");
        const char c = s[i++];
        if (c == '"') return out;
        if (c != '\\') {
          out += c;
          continue;
        }
        if (i >= s.size()) fail("escape incompleto");
        const char e = s[i++];
        switch (e) {
          case '"':
          case '\\':
          case '/':
            out += e;
            break;
          case 'b':
            out += '\b';
            break;
          case 'f':
            out += '\f';
            break;
          case 'n':
            out += '\n';
            break;
          case 'r':
            out += '\r';
            break;
          case 't':
            out += '\t';
            break;
          case 'u': {
            if (i + 4 > s.size()) fail("escape \\u incompleto");
            const unsigned cp =
                static_cast<unsigned>(std::stoul(std::string(s.substr(i, 4)), nullptr, 16));
            i += 4;
            if (cp < 0x80) {
              out += static_cast<char>(cp);
            } else if (cp < 0x800) {
              out += static_cast<char>(0xC0 | (cp >> 6));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
              out += static_cast<char>(0xE0 | (cp >> 12));
              out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            break;
          }
          default:
            fail("escape desconocido");
        }
      }
    }
  };

  Type type_ = Type::Null;
  double number_ = 0;
  bool boolean_ = false;
  std::string str_;
  std::vector<Json> array_;
  std::vector<std::pair<std::string, Json>> object_;
};

}  // namespace tinyllm::testing
