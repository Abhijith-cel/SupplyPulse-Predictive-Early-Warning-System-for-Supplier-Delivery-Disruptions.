#include <stdio.h>
#include <string.h>

#define MAX 5

int stack[MAX];
int top = -1;

void push(void);
void pop(void);
void palindrome(void);
void display(void);

void push(void)
{
    int item;

    if (top == MAX - 1)
    {
        printf("\nStack Overflow! Cannot push an element.\n");
        return;
    }

    printf("\nEnter the element to push: ");
    scanf("%d", &item);

    top++;
    stack[top] = item;

    printf("%d pushed successfully into the stack.\n", item);
}

void pop(void)
{
    if (top == -1)
    {
        printf("\nStack Underflow! Stack is empty.\n");
        return;
    }

    printf("\nPopped element: %d\n", stack[top]);
    top--;
}

void palindrome(void)
{
    int num, original, remainder;
    int tempStack[MAX];
    int tempTop = -1;

    printf("\nEnter a positive integer: ");
    scanf("%d", &num);

    if (num < 0)
    {
        printf("Please enter a positive integer.\n");
        return;
    }

    original = num;

    if (num == 0)
    {
        tempStack[++tempTop] = 0;
    }
    else
    {
        while (num > 0)
        {
            remainder = num % 10;
            tempStack[++tempTop] = remainder;
            num = num / 10;
        }
    }

    num = 0;

    while (tempTop != -1)
    {
        num = num * 10 + tempStack[tempTop];
        tempTop--;
    }

    if (original == num)
        printf("%d is a Palindrome.\n", original);
    else
        printf("%d is NOT a Palindrome.\n", original);
}

void display(void)
{
    int i;

    if (top == -1)
    {
        printf("\nStack is empty.\n");
        return;
    }

    printf("\nStack elements are:\n");

    for (i = top; i >= 0; i--)
    {
        printf("| %d |\n", stack[i]);
    }

    printf("-----\n");
}

int main(void)
{
    int choice;

    while (1)
    {
        printf("\n========== STACK MENU ==========\n");
        printf("1. Push an Element\n");
        printf("2. Pop an Element\n");
        printf("3. Check Palindrome using Stack\n");
        printf("4. Demonstrate Overflow and Underflow\n");
        printf("5. Display Stack\n");
        printf("6. Exit\n");
        printf("================================\n");

        printf("Enter your choice: ");
        scanf("%d", &choice);

        switch (choice)
        {
            case 1:
                push();
                break;

            case 2:
                pop();
                break;

            case 3:
                palindrome();
                break;

            case 4:
                printf("\n--- Overflow Demonstration ---\n");

                if (top == MAX - 1)
                {
                    printf("Stack is already full.\n");
                    printf("Attempting another PUSH will cause Overflow.\n");
                    push();
                }
                else
                {
                    printf("Fill the stack with %d elements to demonstrate Overflow.\n", MAX);

                    while (top < MAX - 1)
                    {
                        push();
                    }

                    printf("\nStack is now full.\n");
                    printf("Attempting one more PUSH:\n");
                    push();
                }

                printf("\n--- Underflow Demonstration ---\n");
                printf("Popping all elements from the stack...\n");

                while (top != -1)
                {
                    pop();
                }

                printf("\nAttempting one more POP:\n");
                pop();

                break;

            case 5:
                display();
                break;

            case 6:
                printf("\nExiting program...\n");
                return 0;

            default:
                printf("\nInvalid choice! Please enter a choice between 1 and 6.\n");
        }
    }

    return 0;
}