import { Link } from 'react-router-dom'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'

export function NotFoundPage() {
  return (
    <div className="mx-auto max-w-md py-12">
      <Card>
        <CardHeader>
          <p className="font-mono text-xs font-semibold text-muted-foreground">404</p>
          <CardTitle>Page Not Found</CardTitle>
          <CardDescription>
            The page you requested does not exist or has not been implemented yet.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Link to="/">
            <Button>Return to Overview</Button>
          </Link>
        </CardContent>
      </Card>
    </div>
  )
}
