;;; test-emacs.el --- Highlighting tests for esl-mode  -*- lexical-binding: t; -*-

;;; Commentary:

;; Run:
;;   emacs -Q --batch -l editor-support/tests/test-emacs.el \
;;     -f ert-run-tests-batch-and-exit

;;; Code:

(require 'ert)

(defconst esl-test-dir
  (file-name-directory (or load-file-name buffer-file-name)))

(add-to-list 'load-path (expand-file-name "../emacs" esl-test-dir))
(require 'esl-mode)

(defconst esl-test-faces
  '(("none")
    ("comment" font-lock-comment-face font-lock-comment-delimiter-face)
    ("string" font-lock-string-face)
    ("template" font-lock-preprocessor-face)
    ("number" font-lock-number-face)
    ("keyword" font-lock-keyword-face)
    ("annotation" font-lock-builtin-face)
    ("type" font-lock-type-face)
    ("constant" font-lock-constant-face)
    ("function" font-lock-function-name-face)
    ("builtin" font-lock-builtin-face)
    ("field" font-lock-property-use-face)
    ("operator" font-lock-operator-face))
  "The faces that each class accepts.")

(defmacro esl-test-with-file (path &rest body)
  "Visit PATH, relative to the test directory, and run BODY."
  (declare (indent 1))
  `(with-temp-buffer
     (insert-file-contents (expand-file-name ,path esl-test-dir))
     (setq buffer-file-name (expand-file-name ,path esl-test-dir))
     (unwind-protect
         (progn
           (set-auto-mode)
           (should (eq major-mode 'esl-mode))
           (font-lock-mode 1)
           (font-lock-ensure)
           ,@body)
       (setq buffer-file-name nil)
       (set-buffer-modified-p nil))))

(defun esl-test-failures ()
  "Return (COUNT . FAILURES) for the assertions in the current buffer."
  (let ((count 0) code-start failures)
    (goto-char (point-min))
    (while (not (eobp))
      (let ((col (cond ((looking-at "#\\s-+\\^ \\([a-z]+\\)$")
                        (save-match-data
                          (- (save-excursion (search-forward "^") (1- (point)))
                             (point))))
                       ((looking-at "# <- \\([a-z]+\\)$") 0))))
        (if (not col)
            (setq code-start (point))
          (let* ((class (match-string-no-properties 1))
                 (want (or (assoc class esl-test-faces)
                           (error "Unknown class %s" class)))
                 (got (get-text-property (+ code-start col) 'face)))
            (setq count (1+ count))
            (unless (if (cdr want) (memq got (cdr want)) (null got))
              (push (format "line %d: expected %s, got %s"
                            (line-number-at-pos) class got)
                    failures)))))
      (forward-line 1))
    (cons count (nreverse failures))))

(ert-deftest esl-test-highlight ()
  "The fixture has the expected faces."
  (esl-test-with-file "highlight.esl"
    (let ((result (esl-test-failures)))
      (should (> (car result) 0))
      (should-not (cdr result)))))

(ert-deftest esl-test-highlight-small-regions ()
  "Highlighting one line at a time gives the same faces."
  (esl-test-with-file "highlight.esl"
    (font-lock-unfontify-buffer)
    (goto-char (point-min))
    (while (not (eobp))
      (save-excursion
        (font-lock-fontify-region (point) (line-end-position)))
      (forward-line 1))
    (should-not (cdr (esl-test-failures)))))

(ert-deftest esl-test-enum-edit ()
  "An edit inside an enum refreshes the whole enum."
  (with-temp-buffer
    (esl-mode)
    (insert "enum e\n  A,\n  B\nend\n")
    (font-lock-ensure)
    (goto-char (point-min))
    (search-forward "B")
    (insert ", C1")
    (save-excursion
      (font-lock-fontify-region (line-beginning-position) (line-end-position)))
    (should (eq (get-text-property (1- (point)) 'face)
                'font-lock-constant-face))))

(ert-deftest esl-test-example ()
  "The example opens without an error."
  (esl-test-with-file "../../examples/example1.esl"
    (should (text-property-any (point-min) (point-max)
                               'face 'font-lock-keyword-face))))

;;; test-emacs.el ends here
