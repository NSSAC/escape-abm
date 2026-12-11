# Editor support for ESL

This directory has plugins for Neovim, Emacs and Visual Studio Code.
The plugins highlight the syntax of `.esl` files.
They do not use tree-sitter.

## Install the Neovim plugin

You need Neovim 0.10 or later.

1. Go to the root of this repository.
2. Link the plugin into the package directory of Neovim:

   ```sh
   mkdir -p ~/.local/share/nvim/site/pack/escape/start
   ln -s "$PWD/editor-support/neovim" ~/.local/share/nvim/site/pack/escape/start/escape-esl
   ```

3. Open an `.esl` file.

## Install the Emacs plugin

You need Emacs 29.1 or later.

1. Add these lines to your Emacs init file.
   Replace `/path/to/escape-abm` with the path of this repository.

   ```elisp
   (add-to-list 'load-path "/path/to/escape-abm/editor-support/emacs")
   (require 'esl-mode)
   ```

2. Restart Emacs.
3. Open an `.esl` file.

As an alternative, Emacs can fetch the plugin from GitHub:

```elisp
(package-vc-install
 '(esl-mode :url "https://github.com/NSSAC/escape-abm"
            :lisp-dir "editor-support/emacs"))
```

## Install the Visual Studio Code extension

You need Visual Studio Code 1.80 or later, Node.js 24 or later, and pnpm.

1. Go to the root of this repository.
2. Build the extension and install it:

   ```sh
   cd editor-support/vscode
   pnpm install
   pnpm run package
   code --install-extension esl-0.1.0.vsix
   ```

3. Open an `.esl` file.

## Known limits

* An assignment such as `scale = 2` at the start of a line in a function
  shows `scale` as a keyword.
  Other words with this behavior are the attribute names of distributions and transitions.
* If you write a complete block on one line, the plugins highlight only part of it.

## Run the tests

Run these commands from the root of the repository:

```sh
nvim --clean --headless -l editor-support/tests/test-neovim.lua
emacs -Q --batch -l editor-support/tests/test-emacs.el -f ert-run-tests-batch-and-exit
pnpm --dir editor-support/vscode install
pnpm --dir editor-support/vscode test
```

The tests read `tests/highlight.esl`.
In that file, a comment with a caret gives the expected class
of the character above the caret.
If you change a highlighting rule, change all the plugins and this file.
