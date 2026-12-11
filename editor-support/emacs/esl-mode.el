;;; esl-mode.el --- Major mode for the Epidemic Simulator Language  -*- lexical-binding: t; -*-

;; Author: Parantapa Bhattacharya
;; Version: 0.1.0
;; Package-Requires: ((emacs "29.1"))
;; Keywords: languages
;; URL: https://github.com/NSSAC/escape-abm

;;; Commentary:

;; This mode highlights the syntax of ESL,
;; the language of the ESCAPE simulator compiler.

;;; Code:

(defvar esl-mode-syntax-table
  (let ((table (make-syntax-table)))
    (modify-syntax-entry ?# "<" table)
    (modify-syntax-entry ?\n ">" table)
    (modify-syntax-entry ?\" "\"" table)
    (modify-syntax-entry ?\\ "\\" table)
    (modify-syntax-entry ?_ "_" table)
    (dolist (char '(?+ ?- ?* ?/ ?% ?= ?! ?< ?> ?& ?| ?. ?, ?: ?\; ?'))
      (modify-syntax-entry char "." table))
    table)
  "Syntax table for `esl-mode'.")

(defconst esl--id "[a-zA-Z][a-zA-Z0-9_]*"
  "Regexp that matches an ESL identifier.")

(defconst esl--ref (concat esl--id "\\(?:\\." esl--id "\\)*")
  "Regexp that matches an ESL reference.")

(defconst esl--annotation
  (concat "\\_<\\(?:\\(?:\\(?:source\\|target\\)\\s-+\\)?node\\s-+key"
          "\\|static\\|save\\)\\_>")
  "Regexp that matches an annotation of a node or edge field.")

(defconst esl--distribution
  (regexp-opt '("discrete" "normal" "uniform" "gamma" "exponential" "pert"))
  "Regexp that matches the kind of a distribution.")

(defconst esl--blocks
  '(("^\\s-*enum\\_>" . "\\_<end\\_>")
    ("{%" . "%}")
    ("{{" . "}}"))
  "Constructs that can span lines, as (START-REGEXP . END-REGEXP).")

(defun esl--search-code (regexp)
  "Search forward for REGEXP outside comments and strings.
Return the start of the match, or nil."
  (let (found)
    (while (and (not found) (re-search-forward regexp nil t))
      (let ((start (match-beginning 0)))
        (unless (save-excursion (save-match-data (nth 8 (syntax-ppss start))))
          (setq found start))))
    found))

(defun esl--block-around (pos)
  "Return the bounds of a multi-line construct around POS, or nil."
  (catch 'bounds
    (dolist (block esl--blocks)
      (save-excursion
        (goto-char pos)
        (when (re-search-backward (car block) nil t)
          (let ((start (match-beginning 0)))
            (goto-char (match-end 0))
            (when (and (if (string= (cdr block) "\\_<end\\_>")
                           (esl--search-code (cdr block))
                         (re-search-forward (cdr block) nil t))
                       (> (point) pos))
              (throw 'bounds (cons start (point))))))))))

(defvar font-lock-beg)
(defvar font-lock-end)

(defun esl--extend-region ()
  "Extend the font-lock region to hold complete multi-line constructs."
  (let ((old-beg font-lock-beg)
        (old-end font-lock-end))
    (dolist (pos (list font-lock-beg font-lock-end))
      (when-let* ((bounds (esl--block-around pos)))
        (setq font-lock-beg (min font-lock-beg (car bounds))
              font-lock-end (max font-lock-end (cdr bounds)))))
    (or (/= old-beg font-lock-beg)
        (/= old-end font-lock-end))))

(defun esl--enum-limit ()
  "Return the position of the `end' that closes the enum at point."
  (save-excursion
    (or (esl--search-code "\\_<end\\_>") (line-end-position))))

(defconst esl-font-lock-keywords
  `(;; Templates.
    ("{%[^%]+%}" 0 'font-lock-preprocessor-face keep)
    ("{{[^}]+}}" 0 'font-lock-preprocessor-face keep)

    ;; Numbers.
    (,(concat "\\(?:\\_<[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)"
              "\\(?:[eE][+-]?[0-9]+\\)?")
     0 'font-lock-number-face)

    ;; Fields.
    (,(concat "\\.\\s-*\\(" esl--id "\\)") 1 'font-lock-property-use-face)

    ;; Enums.
    (,(concat "^\\s-*\\(enum\\)\\s-+\\(" esl--id "\\)")
     (1 'font-lock-keyword-face)
     (2 'font-lock-type-face)
     (,(concat "\\_<" esl--id) (esl--enum-limit) nil
      (0 'font-lock-constant-face)))

    ;; States in transitions and transmissions.
    (,(concat "^\\s-*\\(" esl--id "\\)\\(?:\\." esl--id "\\)*\\s-*"
              "\\(?:=>\\s-*\\(" esl--id "\\)\\(?:\\." esl--id "\\)*\\s-*\\)?"
              "->\\s-*\\(" esl--id "\\)")
     (1 'font-lock-constant-face)
     (2 'font-lock-constant-face nil t)
     (3 'font-lock-constant-face))

    ;; Contextual keywords.
    ("^\\s-*\\(node\\|edge\\)\\_>\\s-*\\(?:[^:. \t\n]\\|$\\)"
     1 'font-lock-keyword-face)
    (,(concat "^\\s-*\\(" esl--distribution "\\)\\s-+\\(" esl--id "\\)")
     (1 'font-lock-keyword-face)
     (2 'font-lock-function-name-face))
    ("^\\s-*\\(transition\\|transmission\\)\\s-*\\(?:#\\|$\\)"
     1 'font-lock-keyword-face)
    (,(concat "^\\s-*\\("
              (regexp-opt '("susceptibility" "infectivity"
                            "transmissibility" "enabled"))
              "\\)\\(?:\\s-+[a-zA-Z0-9_]\\|\\s-+\\.[0-9]\\|\\s-*[[({]\\)")
     1 'font-lock-keyword-face)
    (,(concat "^\\s-*\\(state\\s-+type\\)\\s-+\\(" esl--id "\\)")
     (1 'font-lock-keyword-face)
     (2 'font-lock-type-face))
    (,(concat "\\(?:^\\|,\\)\\s-*\\("
              (regexp-opt '("p" "v" "mean" "std" "min" "max" "low" "high"
                            "shape" "scale" "mode" "gamma" "dwell"))
              "\\)\\s-*=\\(?:[^=]\\|$\\)")
     1 'font-lock-keyword-face)
    (,(concat "^\\s-*\\(?:\\(?:node\\|edge\\)\\s-+\\)?" esl--id
              "\\s-*:\\s-*" esl--ref "\\s-+\\(" esl--annotation "\\)")
     (1 'font-lock-builtin-face)
     (,(concat "\\=\\s-+\\(" esl--annotation "\\)") nil nil
      (1 'font-lock-builtin-face)))

    ;; Reserved words.
    (,(regexp-opt '("enum" "global" "config" "statistic" "distribution"
                    "contagion" "nodeset" "edgeset" "def" "var" "end"
                    "if" "elif" "else" "switch" "case" "default" "while"
                    "pass" "return"
                    "select" "sample" "apply" "reduce" "print")
                  'symbols)
     0 'font-lock-keyword-face)
    (,(regexp-opt '("and" "or" "not") 'symbols) 0 'font-lock-operator-face)
    (,(regexp-opt '("True" "False" "ABSOLUTE" "RELATIVE"
                    "NUM_TICKS" "CUR_TICK" "NUM_NODES" "NUM_EDGES"
                    "ALL_NODES" "ALL_EDGES")
                  'symbols)
     0 'font-lock-constant-face)
    (,(regexp-opt '("int" "i8" "i16" "i32" "i64"
                    "uint" "u8" "u16" "u32" "u64"
                    "float" "f32" "f64" "size" "bool")
                  'symbols)
     0 'font-lock-type-face)

    ;; Types in declarations.
    (,(concat "\\_<\\(?:global\\|config\\|statistic\\|var\\)\\s-+" esl--id
              "\\s-*:\\s-*\\(" esl--id "\\)")
     1 'font-lock-type-face)
    (,(concat "^\\s-*\\(?:\\(?:node\\|edge\\)\\s-+\\)?\\(" esl--id
              "\\)\\s-*:\\s-*\\(" esl--id "\\)")
     2 (unless (member (match-string 1) '("else" "default"))
         'font-lock-type-face))
    (,(concat "[(,[]\\s-*" esl--id "\\s-*:\\s-*\\(" esl--id "\\)")
     1 'font-lock-type-face)
    (,(concat ")\\s-*->\\s-*\\(" esl--id "\\)") 1 'font-lock-type-face)
    (,(concat "->\\s-*\\(" esl--id "\\)\\s-*\\]") 1 'font-lock-type-face)
    ("\\(?::\\|->\\)\\s-*\\(node\\|edge\\)\\_>" 1 'font-lock-type-face)

    ;; Functions.
    (,(concat "\\_<def\\s-+\\(" esl--id "\\)") 1 'font-lock-function-name-face)
    (,(concat (regexp-opt '("len" "abs" "min" "max" "exp" "exp2" "log" "log2"
                            "pow" "sin" "cos")
                          'symbols)
              "\\s-*(")
     1 'font-lock-builtin-face)
    (,(concat "\\_<\\(" esl--id "\\)\\s-*(") 1 'font-lock-function-name-face)

    ;; Operators.
    ("<-\\|->\\|=>\\|[-+*/%=!<>]=?" 0 'font-lock-operator-face))
  "Font-lock rules for `esl-mode'.
The first rule that matches a piece of text wins.")

;;;###autoload
(define-derived-mode esl-mode prog-mode "ESL"
  "Major mode for the Epidemic Simulator Language."
  (setq-local comment-start "# ")
  (setq-local comment-start-skip "#+\\s-*")
  (setq-local comment-end "")
  (setq-local font-lock-multiline t)
  (setq-local font-lock-defaults '(esl-font-lock-keywords))
  (add-hook 'font-lock-extend-region-functions #'esl--extend-region nil t))

;;;###autoload
(add-to-list 'auto-mode-alist '("\\.esl\\'" . esl-mode))

(provide 'esl-mode)

;;; esl-mode.el ends here
