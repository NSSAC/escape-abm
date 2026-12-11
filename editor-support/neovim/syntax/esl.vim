" Vim syntax file
" Language: ESL (Epidemic Simulator Language)

if exists('b:current_syntax')
  finish
endif

let s:cpo_save = &cpo
set cpo&vim

syn case match
syn sync fromstart

" A `syn keyword` wins over a `syn match` at the same position.
" Thus only reserved words are in this section.
" Words that are also legal identifiers use `syn match` below.

syn keyword eslKeyword global config statistic distribution contagion
syn keyword eslKeyword nodeset edgeset def var end
syn keyword eslKeyword if elif else switch case default while pass return
syn keyword eslKeyword select sample apply reduce print
syn keyword eslOperator and or not
syn keyword eslConstant True False ABSOLUTE RELATIVE
syn keyword eslConstant NUM_TICKS CUR_TICK NUM_NODES NUM_EDGES
syn keyword eslConstant ALL_NODES ALL_EDGES
syn keyword eslType int i8 i16 i32 i64 uint u8 u16 u32 u64
syn keyword eslType float f32 f64 size bool

" If two matches start at the same position, the last one defined wins.
" Thus the rules go from general to specific.
" A rule uses \@<= instead of \zs when its prefix can hold a keyword,
" because \zs cannot look at text that another item consumed.

syn match eslOperator /<-\|->\|=>\|[-+*\/%=!<>]=\=/
syn match eslNumber /\<\d\+\%(\.\d*\)\=\%([eE][+-]\=\d\+\)\=/
syn match eslNumber /\.\d\+\%([eE][+-]\=\d\+\)\=/

" Functions

syn match eslFunction /\<\a\w*\>\ze\s*(/
syn match eslBuiltin /\<\%(len\|abs\|min\|max\|exp\|exp2\|log\|log2\|pow\|sin\|cos\)\>\ze\s*(/
syn match eslFunction /\%(\<def\s\+\)\@<=\a\w*/
syn match eslFunction /\%(^\s*\%(discrete\|normal\|uniform\|gamma\|exponential\|pert\)\s\+\)\@<=\a\w*/

" Types in declarations

syn match eslType /\%(\<\%(global\|config\|statistic\|var\)\s\+\a\w*\s*:\s*\)\@<=\a\w*/
syn match eslType /\%(^\s*\%(\%(else\|default\)\>\)\@!\a\w*\s*:\s*\)\@<=\a\w*/
syn match eslType /\%(^\s*\%(node\|edge\)\s\+\a\w*\s*:\s*\)\@<=\a\w*/
syn match eslType /\%([(,[]\s*\a\w*\s*:\s*\)\@<=\a\w*/
syn match eslType /\%()\s*->\s*\)\@<=\a\w*/
syn match eslType /\%(->\s*\)\@<=\a\w*\ze\s*\]/
syn match eslType /\%(^\s*state\s\+type\s\+\)\@<=\a\w*/
syn match eslType /\%(\%(:\|->\)\s*\)\@<=\%(node\|edge\)\>/

" Contextual keywords

syn match eslKeyword /^\s*\zs\%(node\|edge\)\>\%(\s*[:.]\)\@!/
syn match eslKeyword /^\s*\zs\%(discrete\|normal\|uniform\|gamma\|exponential\|pert\)\ze\s\+\a/
syn match eslKeyword /^\s*\zs\%(transition\|transmission\)\ze\s*\%(#.*\)\=$/
syn match eslKeyword /^\s*\zs\%(susceptibility\|infectivity\|transmissibility\|enabled\)\>\ze\s*\%(\s\w\|[[({]\|\s\.\d\)/
syn match eslKeyword /^\s*\zsstate\s\+type\>\ze\s\+\a/
syn match eslKeyword /\%(\%(^\|,\)\s*\)\@<=\%(p\|v\|mean\|std\|min\|max\|low\|high\|shape\|scale\|mode\|gamma\|dwell\)\>\ze\s*=\%(=\)\@!/

syn match eslAnnotation /\%(^\s*\%(\%(node\|edge\)\s\+\)\=\a\w*\s*:\s*\a[A-Za-z0-9_.]*\s\+\%(\%(\%(\%(source\|target\)\s\+\)\=node\s\+key\|static\|save\)\s\+\)*\)\@<=\%(\%(\%(source\|target\)\s\+\)\=node\s\+key\|static\|save\)\>/

" States in transitions and transmissions

syn match eslConstant /^\s*\zs\a\w*\ze\%(\.\a\w*\)*\s*[-=]>/
syn match eslConstant /\%(^\s*\a[A-Za-z0-9_.]*\s*[-=]>\s*\)\@<=\a\w*/
syn match eslConstant /\%(^\s*\a[A-Za-z0-9_.]*\s*=>\s*\a[A-Za-z0-9_.]*\s*->\s*\)\@<=\a\w*/

" This match starts at the dot, before the word.
" Thus it hides keywords after a dot.

syn match eslField /\.\s*\a\w*/hs=s+1

syn match eslEnumConstant /\<\a\w*\>/ contained
syn match eslEnumName /\%(\<enum\s\+\)\@<=\a\w*/ contained
syn region eslEnum matchgroup=eslKeyword start=/^\s*\zsenum\>/ end=/\<end\>/
      \ contains=eslEnumName,eslEnumConstant,eslComment,eslTemplate

syn region eslTemplate start=/{%/ end=/%}/
syn region eslTemplate start=/{{/ end=/}}/
syn match eslString /"\%([^"\\]\|\\.\)*"/
syn match eslComment /#.*/ contains=@Spell

hi def link eslComment Comment
hi def link eslString String
hi def link eslTemplate PreProc
hi def link eslNumber Number
hi def link eslKeyword Keyword
hi def link eslAnnotation StorageClass
hi def link eslType Type
hi def link eslEnumName Type
hi def link eslConstant Constant
hi def link eslEnumConstant Constant
hi def link eslFunction Function
hi def link eslBuiltin Special
hi def link eslField Identifier
hi def link eslOperator Operator

let b:current_syntax = 'esl'

let &cpo = s:cpo_save
unlet s:cpo_save
