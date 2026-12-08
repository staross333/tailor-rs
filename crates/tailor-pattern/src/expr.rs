//! Arithmetic expressions of the data garments (`spec`): numbers, variables (`waist`, `girth.bust`), `+ - * / ^`,
//! comparisons (`< <= > >= == !=`, 1 or 0), `&&`, `||`, unary `-` / `!`, parentheses and the functions below.
//! Angles are in degrees.
//!
//! min(a, b, ...)  max(a, b, ...)  clamp(x, lo, hi)  abs  sqrt  pow(a, b)  floor  ceil  round  sign
//! sin cos tan asin acos atan (deg)  atan2(y, x) (deg)  hypot(a, b)  lerp(a, b, t)  if(cond, a, b)
//! round05(x) (to 0.5, as PatternFit)  pi

use std::collections::HashMap;

pub type Env = HashMap<String, f32>;

struct P<'a> {
    s: &'a [u8],
    i: usize,
    env: &'a Env,
}

pub fn eval(src: &str, env: &Env) -> Result<f32, String> {
    let mut p = P { s: src.as_bytes(), i: 0, env };
    let v = p.or()?;
    p.ws();
    if p.i < p.s.len() {
        return Err(format!("unexpected '{}' at {} in \"{src}\"", p.s[p.i] as char, p.i));
    }
    if !v.is_finite() {
        return Err(format!("\"{src}\" is not finite ({v})"));
    }
    Ok(v)
}

impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        if self.s[self.i..].starts_with(t.as_bytes()) {
            self.i += t.len();
            true
        } else {
            false
        }
    }
    fn or(&mut self) -> Result<f32, String> {
        let mut a = self.and()?;
        while self.eat("||") {
            let b = self.and()?;
            a = ((a != 0.0) || (b != 0.0)) as i32 as f32;
        }
        Ok(a)
    }
    fn and(&mut self) -> Result<f32, String> {
        let mut a = self.cmp()?;
        while self.eat("&&") {
            let b = self.cmp()?;
            a = ((a != 0.0) && (b != 0.0)) as i32 as f32;
        }
        Ok(a)
    }
    fn cmp(&mut self) -> Result<f32, String> {
        let a = self.add()?;
        for op in ["<=", ">=", "==", "!=", "<", ">"] {
            if self.eat(op) {
                let b = self.add()?;
                let r = match op {
                    "<=" => a <= b,
                    ">=" => a >= b,
                    "==" => (a - b).abs() < 1e-6,
                    "!=" => (a - b).abs() >= 1e-6,
                    "<" => a < b,
                    _ => a > b,
                };
                return Ok(r as i32 as f32);
            }
        }
        Ok(a)
    }
    fn add(&mut self) -> Result<f32, String> {
        let mut a = self.mul()?;
        loop {
            if self.eat("+") {
                a += self.mul()?;
            } else if self.eat("-") {
                a -= self.mul()?;
            } else {
                return Ok(a);
            }
        }
    }
    fn mul(&mut self) -> Result<f32, String> {
        let mut a = self.unary()?;
        loop {
            if self.eat("*") {
                a *= self.unary()?;
            } else if self.eat("/") {
                a /= self.unary()?;
            } else {
                return Ok(a);
            }
        }
    }
    fn unary(&mut self) -> Result<f32, String> {
        if self.eat("-") {
            return Ok(-self.unary()?);
        }
        if self.eat("!") {
            return Ok((self.unary()? == 0.0) as i32 as f32);
        }
        self.pow()
    }
    fn pow(&mut self) -> Result<f32, String> {
        let a = self.atom()?;
        if self.eat("^") {
            return Ok(a.powf(self.unary()?));
        }
        Ok(a)
    }
    fn atom(&mut self) -> Result<f32, String> {
        self.ws();
        if self.eat("(") {
            let v = self.or()?;
            if !self.eat(")") {
                return Err(self.err("missing ')'"));
            }
            return Ok(v);
        }
        let st = self.i;
        let c = *self.s.get(self.i).ok_or_else(|| self.err("expression ends too early"))?;
        if c.is_ascii_digit() || c == b'.' {
            while self.i < self.s.len() && (self.s[self.i].is_ascii_digit() || self.s[self.i] == b'.') {
                self.i += 1;
            }
            if self.i < self.s.len() && (self.s[self.i] == b'e' || self.s[self.i] == b'E') {
                self.i += 1;
                if self.i < self.s.len() && (self.s[self.i] == b'-' || self.s[self.i] == b'+') {
                    self.i += 1;
                }
                while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            let t = std::str::from_utf8(&self.s[st..self.i]).unwrap();
            return t.parse().map_err(|_| self.err(&format!("bad number '{t}'")));
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || b"_.".contains(&self.s[self.i])) {
                self.i += 1;
            }
            let name = std::str::from_utf8(&self.s[st..self.i]).unwrap().to_string();
            if self.eat("(") {
                let mut args = Vec::new();
                if !self.eat(")") {
                    loop {
                        args.push(self.or()?);
                        if self.eat(")") {
                            break;
                        }
                        if !self.eat(",") {
                            return Err(self.err(&format!("expected ',' or ')' in {name}(...)")));
                        }
                    }
                }
                return call(&name, &args).map_err(|e| self.err(&e));
            }
            if name == "pi" {
                return Ok(std::f32::consts::PI);
            }
            return self.env.get(&name).copied().ok_or_else(|| {
                let mut known: Vec<&String> = self.env.keys().filter(|k| !k.contains('.')).collect();
                known.sort();
                self.err(&format!("unknown variable '{name}' (known: {})", known.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ")))
            });
        }
        Err(self.err(&format!("unexpected '{}'", c as char)))
    }
    fn err(&self, m: &str) -> String {
        format!("{m} in \"{}\"", String::from_utf8_lossy(self.s))
    }
}

fn call(f: &str, a: &[f32]) -> Result<f32, String> {
    let n = |k: usize| -> Result<(), String> {
        if a.len() == k {
            Ok(())
        } else {
            Err(format!("{f}() takes {k} argument(s), got {}", a.len()))
        }
    };
    let d = std::f32::consts::PI / 180.0;
    Ok(match f {
        "min" if !a.is_empty() => a.iter().copied().fold(f32::INFINITY, f32::min),
        "max" if !a.is_empty() => a.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        "clamp" => {
            n(3)?;
            a[0].clamp(a[1].min(a[2]), a[2].max(a[1]))
        }
        "abs" => { n(1)?; a[0].abs() }
        "sqrt" => { n(1)?; a[0].max(0.0).sqrt() }
        "pow" => { n(2)?; a[0].powf(a[1]) }
        "floor" => { n(1)?; a[0].floor() }
        "ceil" => { n(1)?; a[0].ceil() }
        "round" => { n(1)?; a[0].round() }
        "round05" => { n(1)?; (a[0] * 2.0).round() * 0.5 }
        "sign" => { n(1)?; if a[0] > 0.0 { 1.0 } else if a[0] < 0.0 { -1.0 } else { 0.0 } }
        "sin" => { n(1)?; (a[0] * d).sin() }
        "cos" => { n(1)?; (a[0] * d).cos() }
        "tan" => { n(1)?; (a[0] * d).tan() }
        "asin" => { n(1)?; a[0].clamp(-1.0, 1.0).asin() / d }
        "acos" => { n(1)?; a[0].clamp(-1.0, 1.0).acos() / d }
        "atan" => { n(1)?; a[0].atan() / d }
        "atan2" => { n(2)?; a[0].atan2(a[1]) / d }
        "hypot" => { n(2)?; a[0].hypot(a[1]) }
        "lerp" => { n(3)?; a[0] + (a[1] - a[0]) * a[2] }
        "if" => { n(3)?; if a[0] != 0.0 { a[1] } else { a[2] } }
        _ => return Err(format!("unknown function {f}()")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        let mut e = Env::new();
        e.insert("waist".into(), 74.0);
        e.insert("girth.bust".into(), 90.0);
        let t = |s: &str| eval(s, &e).unwrap();
        assert_eq!(t("1 + 2 * 3"), 7.0);
        assert_eq!(t("(1 + 2) * 3"), 9.0);
        assert_eq!(t("-2 ^ 2"), -4.0);
        assert_eq!(t("2 ^ -1"), 0.5);
        assert_eq!(t("waist / 4"), 18.5);
        assert_eq!(t("girth.bust + 8"), 98.0);
        assert_eq!(t("max(1, 5, 3) - min(2, 4)"), 3.0);
        assert_eq!(t("clamp(40, 14, 30)"), 30.0);
        assert_eq!(t("if(waist > 70, 1, 2)"), 1.0);
        assert_eq!(t("round05(12.3)"), 12.5);
        assert!((t("sin(90)") - 1.0).abs() < 1e-6);
        assert!((t("atan2(1, 1)") - 45.0).abs() < 1e-4);
        assert_eq!(t("1.5e1"), 15.0);
        assert!(eval("hip + 1", &e).unwrap_err().contains("unknown variable 'hip'"));
        assert!(eval("1 +", &e).is_err());
        assert!(eval("(1", &e).is_err());
        assert!(eval("1 / 0", &e).is_err());
        assert!(eval("foo(1)", &e).is_err());
    }
}
