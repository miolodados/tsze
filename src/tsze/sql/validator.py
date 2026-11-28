"""Validador SQL baseado em AST (SQLGlot) com 4 barreiras independentes de segurança."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError as SQLGlotParseError

from tsze.sql.policy import SQLPolicy


class SQLValidationError(ValueError):
    """Erro lançado quando uma consulta SQL viola a política de segurança ou sintaxe."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ValidatedQuery:
    """Representa uma consulta aprovada pelas barreiras AST e pronta para o executor."""

    sql: str
    original_sql: str
    tables_used: tuple[str, ...]
    limit_enforced: bool
    applied_limit: int


def _collect_cte_names(tree: exp.Expr) -> set[str]:
    """Extrai os nomes de CTEs definidos localmente em cláusulas WITH."""
    cte_names: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            cte_names.add(alias.lower())
    return cte_names


def _extract_func_name(node: exp.Expr) -> str:
    """Obtém o nome normalizado em minúsculas de nós de função SQLGlot."""
    if isinstance(node, exp.Anonymous):
        return (node.name or "").strip().lower()
    sql_name = getattr(node, "sql_name", None)
    if callable(sql_name):
        val = sql_name()
        if isinstance(val, str) and val:
            return val.strip().lower()
    return type(node).__name__.strip().lower()


def _is_root_select_only(node: exp.Expr) -> bool:
    """Aceita apenas SELECT simples ou UNION/INTERSECT/EXCEPT composto por SELECTs."""
    if isinstance(node, exp.Select):
        return True
    if isinstance(node, exp.Subquery):
        return node.this is not None and _is_root_select_only(node.this)
    if isinstance(node, exp.Union):
        left_ok = node.this is not None and _is_root_select_only(node.this)
        right_ok = node.expression is not None and _is_root_select_only(node.expression)
        return left_ok and right_ok
    return False


# Nós estruturais AST que herdam de exp.Func em SQLGlot ou representam expressões nativas seguras
_NON_FUNCTION_FUNC_TYPES: tuple[type[exp.Expr], ...] = tuple(
    t
    for t in (
        exp.And,
        exp.Or,
        exp.Xor,
        exp.Exists,
        getattr(exp, "Negative", None) or getattr(exp, "Neg", None),
        exp.Cast,
        exp.TryCast,
        exp.Extract,
        exp.Case,
        exp.If,
        exp.Anonymous,
    )
    if t is not None
)


class SQLValidator:
    """Valida consultas DuckDB via análise sintática AST antes de qualquer execução.

    Pipeline de validação:

        SQL bruto
           |
           +--> [1] Parser SQLGlot (duckdb) -> rejeita vazio, erro sintático e > 1 statement
           +--> [2] Raiz SELECT/UNION apenas -> bloqueia DDL, DML, COPY, PRAGMA, ATTACH, SET
           +--> [3] Resolução de CTEs + Allowlist de tabelas -> bloqueia catálogos externos
           +--> [4] Inspeção de funções + injeção/teto de LIMIT N -> ValidatedQuery
    """

    def __init__(self, policy: SQLPolicy) -> None:
        self.policy = policy

    def validate(self, raw_sql: str) -> ValidatedQuery:
        """Valida `raw_sql` e retorna `ValidatedQuery` com LIMIT garantido."""
        if not isinstance(raw_sql, str) or not raw_sql.strip():
            raise SQLValidationError("EMPTY_SQL", "A consulta SQL está vazia.")

        cleaned = raw_sql.strip().rstrip(";").strip()
        if not cleaned:
            raise SQLValidationError("EMPTY_SQL", "A consulta SQL está vazia após remoção de ';'.")

        try:
            expressions = sqlglot.parse(raw_sql, read="duckdb")
        except SQLGlotParseError as exc:
            raise SQLValidationError("SYNTAX_ERROR", f"Erro de sintaxe SQL: {exc}") from exc

        non_empty = [e for e in expressions if e is not None]
        if len(non_empty) != 1:
            raise SQLValidationError(
                "MULTI_STATEMENT",
                f"É permitido exatamente 1 comando por consulta; encontrados {len(non_empty)}.",
            )

        tree = non_empty[0]

        # Barreira 1: bloqueia DDL, DML, PRAGMA, SET, COPY, ATTACH, CALL, EXPORT etc.
        if not _is_root_select_only(tree):
            raise SQLValidationError(
                "FORBIDDEN_STATEMENT",
                f"Apenas consultas SELECT são permitidas (recebido: {type(tree).__name__}).",
            )

        # Garante também ausência de nós de escrita ou comandos administrativos em subárvores
        forbidden_nodes = tuple(
            cls
            for cls in (
                getattr(exp, name, None)
                for name in (
                    "Insert",
                    "Update",
                    "Delete",
                    "Drop",
                    "Create",
                    "Alter",
                    "Command",
                    "Pragma",
                    "Set",
                    "Copy",
                    "Attach",
                    "Detach",
                )
            )
            if cls is not None
        )
        for node in tree.walk():
            if isinstance(node, forbidden_nodes):
                raise SQLValidationError(
                    "FORBIDDEN_NODE",
                    f"Operação SQL proibida detectada na AST: {type(node).__name__}.",
                )

        if not self.policy.allow_ctes and any(tree.find_all(exp.CTE)):
            raise SQLValidationError(
                "CTE_DISABLED", "CTEs (WITH) estão desabilitadas nesta política."
            )

        # Bloqueia ReadCSV / funções de tabela ANTES de validar nomes simples de tabela
        read_csv_cls = getattr(exp, "ReadCSV", None)
        if read_csv_cls is not None:
            for tf in tree.find_all(read_csv_cls):
                raise SQLValidationError(
                    "FORBIDDEN_FUNCTION",
                    f"Leitura externa bloqueada: {tf.sql(dialect='duckdb')}",
                )

        # Barreira 2: allowlist estrita de tabelas fora de CTEs
        cte_names = _collect_cte_names(tree)
        tables_used: list[str] = []
        for tbl in tree.find_all(exp.Table):
            if isinstance(tbl.this, exp.Func):
                fname = _extract_func_name(tbl.this)
                raise SQLValidationError(
                    "FORBIDDEN_FUNCTION",
                    f"Função de tabela externa não permitida: '{fname}'.",
                )
            if tbl.db or tbl.catalog:
                tbl_sql = tbl.sql(dialect="duckdb")
                raise SQLValidationError(
                    "FORBIDDEN_SCHEMA_QUALIFIER",
                    f"Qualificador de banco/schema não permitido na tabela '{tbl_sql}'.",
                )
            tname = (tbl.name or "").strip().lower()
            if not tname:
                raise SQLValidationError(
                    "INVALID_TABLE_EXPRESSION",
                    "Expressão de tabela inválida ou baseada em função não é permitida.",
                )
            if tname in cte_names:
                continue
            if tname not in self.policy.allowed_tables:
                raise SQLValidationError(
                    "TABLE_NOT_ALLOWED",
                    f"Tabela '{tname}' não faz parte da allowlist do catálogo autorizado.",
                )
            if tname not in tables_used:
                tables_used.append(tname)

        # Barreira 3: bloqueia funções externas / I/O e exige allowlist de funções
        for fn in tree.find_all(exp.Func):
            fname = _extract_func_name(fn)
            if fname in self.policy.blocked_functions:
                raise SQLValidationError(
                    "FORBIDDEN_FUNCTION",
                    f"Função externa ou administrativa proibida: '{fname}'.",
                )
            if isinstance(fn, _NON_FUNCTION_FUNC_TYPES) and not isinstance(fn, exp.Anonymous):
                continue
            if fname in self.policy.allowed_functions:
                continue
            raise SQLValidationError(
                "FUNCTION_NOT_ALLOWED",
                f"Função '{fname}' não está na allowlist segura de funções SQL.",
            )

        # Barreira 4: garante LIMIT <= max_rows no nó raiz
        limit_node = tree.args.get("limit")
        limit_enforced = False
        applied_limit = self.policy.max_rows

        if isinstance(limit_node, exp.Limit) and limit_node.expression is not None:
            lim_expr = limit_node.expression
            if not isinstance(lim_expr, exp.Literal) or lim_expr.is_string:
                raise SQLValidationError(
                    "INVALID_LIMIT",
                    "Cláusula LIMIT deve utilizar um inteiro literal positivo.",
                )
            try:
                requested = int(str(lim_expr.this))
            except (TypeError, ValueError) as exc:
                raise SQLValidationError(
                    "INVALID_LIMIT",
                    "Cláusula LIMIT deve utilizar um inteiro literal positivo.",
                ) from exc
            if requested <= 0:
                raise SQLValidationError(
                    "INVALID_LIMIT",
                    "Cláusula LIMIT deve ser maior que zero.",
                )
            if requested > self.policy.max_rows:
                tree.set("limit", exp.Limit(expression=exp.Literal.number(self.policy.max_rows)))
                limit_enforced = True
                applied_limit = self.policy.max_rows
            else:
                applied_limit = requested
        else:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(self.policy.max_rows)))
            limit_enforced = True
            applied_limit = self.policy.max_rows

        final_sql = tree.sql(dialect="duckdb")
        return ValidatedQuery(
            sql=final_sql,
            original_sql=raw_sql,
            tables_used=tuple(tables_used),
            limit_enforced=limit_enforced,
            applied_limit=applied_limit,
        )
